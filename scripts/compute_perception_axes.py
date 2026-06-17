"""离线计算 CLAP 派生感知轴，写入 track_perception 表。

设计：
- 不做盲目 PCA，用「语义对立锚词」构造可解释的方向向量
- 每个轴 = 多个正面锚词的平均 embedding - 多个负面锚词的平均 embedding
- 每首歌在该轴上的 raw score = audio_emb · axis_unit_vec
- 1223 首跑完后做 minmax 归一化到 [0, 1]
- 同时把 axis 向量本身存下来（npy）供前端 vibe label 计算用

锚词改了之后递增 AXES_VERSION，便于做 A/B 对比。

用法：
    python scripts/compute_perception_axes.py                  # 默认重算所有
    python scripts/compute_perception_axes.py --dry-run        # 只打印 axes 向量和样例分布，不入库
    python scripts/compute_perception_axes.py --apply-schema   # 先跑 CREATE TABLE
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

AXES_VERSION = "v1"

# 每个轴的「正面锚词」（朝着 1）和「负面锚词」（朝着 0）
# 选 3-5 个同义/近义词降低单词偶然性
AXIS_ANCHORS: dict[str, dict[str, list[str]]] = {
    "warmth": {
        "positive": [
            "warm acoustic intimate music",
            "soft analog vintage sound",
            "cozy organic wooden timbre",
            "human voice close mic recording",
        ],
        "negative": [
            "cold metallic synthetic sound",
            "harsh digital sharp tones",
            "sterile clinical electronic",
            "robotic mechanical timbre",
        ],
    },
    "density": {
        "positive": [
            "dense layered busy arrangement",
            "wall of sound thick mix",
            "full crowded orchestration",
            "many instruments playing simultaneously",
        ],
        "negative": [
            "sparse minimal arrangement",
            "ambient silent empty space",
            "single instrument solo quiet",
            "lo-fi bare bones recording",
        ],
    },
    "tension": {
        "positive": [
            "anxious restless tense music",
            "dissonant unsettling tones",
            "urgent driving aggressive",
            "dark suspenseful build up",
        ],
        "negative": [
            "relaxed peaceful calm music",
            "soothing gentle lullaby",
            "meditative tranquil ambient",
            "easy listening laid back",
        ],
    },
    "brightness": {
        "positive": [
            "bright uplifting joyful music",
            "sunny major key happy",
            "cheerful playful energetic",
            "optimistic radiant melodies",
        ],
        "negative": [
            "dark gloomy melancholic music",
            "sad somber minor key",
            "depressive heavy sorrowful",
            "moody overcast atmosphere",
        ],
    },
}

AXIS_NAMES = list(AXIS_ANCHORS.keys())


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(x))
    return x / max(n, 1e-8)


def build_axes() -> dict[str, np.ndarray]:
    """用 CLAP text encoder 把锚词转成轴方向向量。"""
    from src.agent.tools import get_encoder

    encoder = get_encoder()
    encoder._ensure_loaded()

    axes: dict[str, np.ndarray] = {}
    for axis_name, anchors in AXIS_ANCHORS.items():
        pos_embs = encoder.encode_text(anchors["positive"])
        neg_embs = encoder.encode_text(anchors["negative"])
        pos_mean = _l2_normalize(pos_embs.mean(axis=0))
        neg_mean = _l2_normalize(neg_embs.mean(axis=0))
        direction = _l2_normalize(pos_mean - neg_mean)
        axes[axis_name] = direction.astype(np.float32)
        print(f"  [axis] {axis_name:11s}  ||pos-neg||={np.linalg.norm(pos_mean - neg_mean):.3f}")
    return axes


def project_all_tracks(axes: dict[str, np.ndarray]) -> list[tuple[str, dict[str, float]]]:
    """对每首歌投影到 4 个轴。返回 (track_id, {axis_name: raw_score, ...}) 列表。"""
    with conn_ctx() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT track_id, embedding FROM track_embeddings ORDER BY track_id"
        )
        rows = cur.fetchall()

    print(f"  [project] {len(rows)} tracks")

    raw: dict[str, list[float]] = {a: [] for a in AXIS_NAMES}
    track_ids: list[str] = []

    for track_id, emb in rows:
        # pgvector 返回 numpy.ndarray（已注册 register_vector）
        emb_unit = _l2_normalize(np.asarray(emb, dtype=np.float32))
        track_ids.append(track_id)
        for axis_name, axis_vec in axes.items():
            raw[axis_name].append(float(np.dot(emb_unit, axis_vec)))

    # 转 numpy，做 minmax 归一化到 [0, 1]
    normalized: dict[str, np.ndarray] = {}
    for axis_name in AXIS_NAMES:
        arr = np.array(raw[axis_name], dtype=np.float32)
        lo, hi = float(arr.min()), float(arr.max())
        span = max(hi - lo, 1e-6)
        normalized[axis_name] = (arr - lo) / span
        print(
            f"  [norm]  {axis_name:11s}  raw=[{lo:+.3f},{hi:+.3f}]  "
            f"mean_norm={normalized[axis_name].mean():.3f}"
        )

    out: list[tuple[str, dict[str, float]]] = []
    for i, tid in enumerate(track_ids):
        out.append(
            (tid, {a: float(normalized[a][i]) for a in AXIS_NAMES})
        )
    return out


def upsert_perception(rows: list[tuple[str, dict[str, float]]]) -> None:
    sql = """
        INSERT INTO track_perception
            (track_id, warmth, density, tension, brightness, axes_version)
        VALUES (%s, %s, %s, %s, %s, %s)
        ON CONFLICT (track_id) DO UPDATE SET
            warmth       = EXCLUDED.warmth,
            density      = EXCLUDED.density,
            tension      = EXCLUDED.tension,
            brightness   = EXCLUDED.brightness,
            axes_version = EXCLUDED.axes_version,
            created_at   = NOW();
    """
    with conn_ctx() as conn, conn.cursor() as cur:
        for tid, scores in rows:
            cur.execute(
                sql,
                (
                    tid,
                    scores["warmth"],
                    scores["density"],
                    scores["tension"],
                    scores["brightness"],
                    AXES_VERSION,
                ),
            )
    print(f"  [db] upserted {len(rows)} rows (axes_version={AXES_VERSION})")


def save_axes(axes: dict[str, np.ndarray]) -> Path:
    """把 4 个轴方向向量保存到 data/perception_axes_{version}.npz，供 API 服务运行时计算 query vibe 用。"""
    out_dir = ROOT / "data"
    out_dir.mkdir(exist_ok=True)
    path = out_dir / f"perception_axes_{AXES_VERSION}.npz"
    np.savez(path, **axes)
    print(f"  [save] axes saved to {path}")
    return path


def sample_distribution(rows: list[tuple[str, dict[str, float]]], n: int = 5) -> None:
    """抽样几首歌看分布是否符合直觉。"""
    print("\n  [sample] 各轴极端代表：")
    for axis in AXIS_NAMES:
        sorted_rows = sorted(rows, key=lambda r: r[1][axis])
        with conn_ctx() as conn, conn.cursor() as cur:

            def names_for(ids: list[str]) -> list[tuple[str, str, float]]:
                cur.execute(
                    "SELECT track_id, name, artists FROM tracks WHERE track_id = ANY(%s)",
                    (ids,),
                )
                meta = {tid: (nm, ars) for tid, nm, ars in cur.fetchall()}
                return [(meta[i][0], meta[i][1][0] if meta[i][1] else "?", 0.0) for i in ids if i in meta]

            low_ids = [r[0] for r in sorted_rows[:n]]
            high_ids = [r[0] for r in sorted_rows[-n:]]
            low = names_for(low_ids)
            high = names_for(high_ids)

        print(f"\n    --- {axis.upper()} ---")
        print(f"    最低 {n} 首:")
        for (nm, ar, _), (_, sc) in zip(low, [(i, sorted_rows[k][1][axis]) for k, i in enumerate(low_ids)]):
            print(f"      [{sc:.2f}] {ar} — {nm}")
        print(f"    最高 {n} 首:")
        for (nm, ar, _), (_, sc) in zip(
            high,
            [(i, sorted_rows[-n + k][1][axis]) for k, i in enumerate(high_ids)],
        ):
            print(f"      [{sc:.2f}] {ar} — {nm}")


def apply_schema() -> None:
    schema_path = ROOT / "src" / "db" / "schema.sql"
    with conn_ctx(register_pgvector=False) as conn, conn.cursor() as cur:
        cur.execute(schema_path.read_text(encoding="utf-8"))
    print(f"  [schema] applied {schema_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="不入库，只算 + 打印分布")
    parser.add_argument("--apply-schema", action="store_true", help="先跑 schema.sql（幂等）")
    args = parser.parse_args()

    if args.apply_schema:
        print("[1/5] apply schema")
        apply_schema()

    print("[2/5] build axes from anchor words")
    axes = build_axes()

    print("[3/5] project all tracks onto axes")
    rows = project_all_tracks(axes)

    print("[4/5] sample distribution check")
    sample_distribution(rows, n=3)

    if args.dry_run:
        print("\n[dry-run] 已跳过入库")
        return

    print("\n[5/5] upsert into DB + save axes npz")
    upsert_perception(rows)
    save_axes(axes)

    print("\n[done]")


if __name__ == "__main__":
    main()
