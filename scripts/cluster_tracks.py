"""Phase 3 Step 3+4：聚类 + UMAP 2D → track_clusters + clusters。

流程（详见 docs/phase3_workflow.md §4 + §10.2）：
    1. 拉曲库内（in_liked_songs=TRUE）且有 CLAP embedding 的歌 → (N, 512)
    2. UMAP 512→2D（单次投影，聚类与可视化共用同一坐标）
    3. 在 2D 坐标上 KMeans，k 从 --k-min 到 --k-max 各算 silhouette，取最高分
    4. 写 track_clusters（track_id, cluster_id, umap_x/y）+ clusters（簇心+大小，name 留空）

用法：
    python scripts/cluster_tracks.py                       # 默认 v1, k∈[15,20]
    python scripts/cluster_tracks.py --version v2 --k-min 12 --k-max 24
    python scripts/cluster_tracks.py --dry-run             # 只算 + 打印，不写库

name/description 由 scripts/name_clusters.py 后续回填。重跑同 version 会先清旧结果。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

from src.db.connection import conn_ctx  # noqa: E402


def load_embeddings() -> tuple[list[str], np.ndarray]:
    """曲库内 + 有 embedding 的歌 → (track_ids, (N,512) float32 L2 归一化)。"""
    with conn_ctx() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT e.track_id, e.embedding
            FROM track_embeddings e
            JOIN tracks t USING (track_id)
            WHERE t.in_liked_songs = TRUE AND t.excluded = FALSE
            ORDER BY e.track_id
            """
        )
        rows = cur.fetchall()
    ids = [r[0] for r in rows]
    mat = np.asarray([np.asarray(r[1], dtype=np.float32) for r in rows], dtype=np.float32)
    # L2 归一化（cosine 语义）
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    mat = mat / np.maximum(norms, 1e-8)
    return ids, mat


def run_umap(mat: np.ndarray, n_neighbors: int, min_dist: float, seed: int) -> np.ndarray:
    import umap  # lazy import（加载慢）

    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        metric="cosine",
        random_state=seed,
    )
    return reducer.fit_transform(mat).astype(np.float32)


def pick_k_and_cluster(
    coords: np.ndarray, k_min: int, k_max: int, seed: int
) -> tuple[int, np.ndarray]:
    """在 2D 坐标上对每个 k 跑 KMeans，用 silhouette 选最佳 k。返回 (best_k, labels)。"""
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    best = None  # (score, k, labels)
    print(f"\n  [select k] silhouette（越高越好）：")
    for k in range(k_min, k_max + 1):
        km = KMeans(n_clusters=k, random_state=seed, n_init=10)
        labels = km.fit_predict(coords)
        score = silhouette_score(coords, labels)
        marker = ""
        if best is None or score > best[0]:
            best = (score, k, labels)
            marker = "  ← 当前最佳"
        print(f"    k={k:2d}  silhouette={score:.4f}{marker}")
    return best[1], best[2]


def write_clusters(
    version: str, ids: list[str], coords: np.ndarray, labels: np.ndarray
) -> None:
    k = int(labels.max()) + 1
    with conn_ctx() as conn, conn.cursor() as cur:
        # 清旧版本（幂等重跑）
        cur.execute("DELETE FROM track_clusters WHERE clustering_version = %s", (version,))
        cur.execute("DELETE FROM clusters WHERE clustering_version = %s", (version,))

        cur.executemany(
            """
            INSERT INTO track_clusters (track_id, cluster_id, umap_x, umap_y, clustering_version)
            VALUES (%s, %s, %s, %s, %s)
            """,
            [
                (ids[i], int(labels[i]), float(coords[i, 0]), float(coords[i, 1]), version)
                for i in range(len(ids))
            ],
        )

        # 每簇大小 + 簇心
        cluster_rows = []
        for cid in range(k):
            mask = labels == cid
            size = int(mask.sum())
            cx = float(coords[mask, 0].mean())
            cy = float(coords[mask, 1].mean())
            cluster_rows.append((cid, version, size, cx, cy))
        cur.executemany(
            """
            INSERT INTO clusters (cluster_id, clustering_version, size, centroid_x, centroid_y)
            VALUES (%s, %s, %s, %s, %s)
            """,
            cluster_rows,
        )
    print(f"\n  [db] 写入 {len(ids)} 首 → {k} 个簇（version={version}）")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", default="v1", help="clustering_version 标签")
    parser.add_argument("--k-min", type=int, default=15)
    parser.add_argument("--k-max", type=int, default=20)
    parser.add_argument("--n-neighbors", type=int, default=25)
    parser.add_argument("--min-dist", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true", help="只算 + 打印，不写库")
    args = parser.parse_args()

    print(f"[1/4] 加载曲库 embedding")
    ids, mat = load_embeddings()
    print(f"  {len(ids)} 首 × {mat.shape[1]} 维")

    print(f"[2/4] UMAP 512→2D (n_neighbors={args.n_neighbors}, min_dist={args.min_dist})")
    coords = run_umap(mat, args.n_neighbors, args.min_dist, args.seed)
    print(f"  坐标范围 x=[{coords[:,0].min():.2f},{coords[:,0].max():.2f}] "
          f"y=[{coords[:,1].min():.2f},{coords[:,1].max():.2f}]")

    print(f"[3/4] KMeans + silhouette 选 k∈[{args.k_min},{args.k_max}]")
    best_k, labels = pick_k_and_cluster(coords, args.k_min, args.k_max, args.seed)

    # 簇大小分布
    sizes = np.bincount(labels)
    print(f"\n  最佳 k={best_k}，簇大小：{sorted(sizes.tolist(), reverse=True)}")

    if args.dry_run:
        print("\n[dry-run] 跳过写库")
        return

    print(f"[4/4] 写库")
    write_clusters(args.version, ids, coords, labels)
    print("\n[done]")


if __name__ == "__main__":
    main()
