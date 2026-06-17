"""增量把新收藏歌放进已有的歌单地图（Phase 6.5 后续）。

不重算 UMAP、不动老点：用 CLAP 最近邻把新歌"塞"进当前地图——
  位置     = 邻居 umap 坐标的相似度加权均值
  cluster = 邻居的相似度加权多数

稳定（老点不漂移）+ 实时 + 保留簇名。长期累积偏移由定期全量重建
（scripts/cluster_tracks.py，bump clustering_version）纠正。

触发：run_embedding_blocking 末尾（embedding 落库后）。覆盖 like / is-liked 回填 /
启动 reconcile 三条路径——reconcile 还会把"有 embedding 但漏在图外"的历史歌补上。
"""

from __future__ import annotations

import logging
from typing import Optional

from src.db.connection import conn_ctx

log = logging.getLogger(__name__)

_KNN = 10  # 取多少个 CLAP 最近邻来定位 + 投票


def _latest_version() -> Optional[str]:
    """当前生效的地图版本 = clusters 表里最新的 clustering_version。无图则 None。"""
    with conn_ctx() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT clustering_version FROM clusters ORDER BY created_at DESC LIMIT 1"
        )
        row = cur.fetchone()
    return row[0] if row else None


def place_tracks_in_map(track_ids: list[str], k: int = _KNN) -> int:
    """把这些 track 增量放进当前地图版本。返回成功放入数量。幂等（已在图上/无 embedding 会跳过）。"""
    ids = [t for t in (track_ids or []) if t]
    if not ids:
        return 0

    version = _latest_version()
    if version is None:
        log.info("[map-place] 还没有地图（clusters 为空），跳过增量放置")
        return 0

    placed = 0
    for tid in ids:
        try:
            if _place_one(tid, version, k):
                placed += 1
        except Exception:  # noqa: BLE001 —— 单首失败不影响其余（各自独立事务）
            log.exception("[map-place] 放置失败 track=%s", tid)

    if placed:
        log.info("[map-place] %d 首新歌已上图 (version=%s)", placed, version)
    return placed


def _place_one(track_id: str, version: str, k: int) -> bool:
    """单首：独立事务。返回是否真的插入了一行。"""
    with conn_ctx() as conn, conn.cursor() as cur:
        # 必须有 embedding（iTunes 反查不到预览的歌不会有 → 自然跳过）
        cur.execute("SELECT 1 FROM track_embeddings WHERE track_id = %s", (track_id,))
        if cur.fetchone() is None:
            return False

        # 已在该版本图上 → 幂等跳过
        cur.execute(
            "SELECT 1 FROM track_clusters WHERE track_id = %s AND clustering_version = %s",
            (track_id, version),
        )
        if cur.fetchone() is not None:
            return False

        # CLAP 最近邻：只在"当前版本已上图"的歌里找（它们才有 umap 坐标），排除自己
        cur.execute(
            """
            SELECT tc.cluster_id, tc.umap_x, tc.umap_y,
                   1 - (e.embedding <=> (
                       SELECT embedding FROM track_embeddings WHERE track_id = %(seed)s
                   )) AS sim
            FROM track_clusters tc
            JOIN track_embeddings e USING (track_id)
            WHERE tc.clustering_version = %(ver)s AND tc.track_id <> %(seed)s
            ORDER BY e.embedding <=> (
                SELECT embedding FROM track_embeddings WHERE track_id = %(seed)s
            )
            LIMIT %(k)s
            """,
            {"seed": track_id, "ver": version, "k": k},
        )
        rows = cur.fetchall()
        if not rows:
            return False

        # 相似度加权（clamp >=0 防负权）：位置取加权均值，cluster 取加权多数
        wsum = 0.0
        wx = 0.0
        wy = 0.0
        votes: dict[int, float] = {}
        for cluster_id, ux, uy, sim in rows:
            w = max(float(sim), 0.0) + 1e-6
            wsum += w
            wx += w * float(ux)
            wy += w * float(uy)
            votes[cluster_id] = votes.get(cluster_id, 0.0) + w

        umap_x = wx / wsum
        umap_y = wy / wsum
        chosen_cluster = max(votes.items(), key=lambda kv: kv[1])[0]

        cur.execute(
            """
            INSERT INTO track_clusters (track_id, cluster_id, umap_x, umap_y, clustering_version)
            VALUES (%s, %s, %s, %s, %s)
            ON CONFLICT (track_id, clustering_version) DO NOTHING
            """,
            (track_id, chosen_cluster, umap_x, umap_y, version),
        )
        # 维护簇大小（簇心暂不重算——单点影响可忽略，全量重建会校真）
        cur.execute(
            "UPDATE clusters SET size = size + 1 WHERE cluster_id = %s AND clustering_version = %s",
            (chosen_cluster, version),
        )
    return True
