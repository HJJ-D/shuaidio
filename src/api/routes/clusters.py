"""歌单地图端点（Phase 6.5）。

GET /api/clusters/map?version=v1
    一次性返回整张地图：所有曲库歌的 2D 坐标 + 簇归属 + 簇元数据（名字/簇心）。
    前端 LibraryMap 渲染散点用。

GET /api/tracks/{track_id}/neighbors?k=8
    某首歌的 CLAP 余弦最近邻（走 pgvector HNSW 索引）。
    前端点击地图上一个点时，底栏展示"最相似的几首"。
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from src.db.connection import conn_ctx

router = APIRouter()


@router.get("/clusters/map")
def clusters_map(version: str = Query(default="v1", max_length=32)):
    """整张地图数据：points（每首歌）+ clusters（簇元数据）。"""
    with conn_ctx() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT tc.track_id, t.name, t.artists[1], tc.umap_x, tc.umap_y, tc.cluster_id
            FROM track_clusters tc
            JOIN tracks t USING (track_id)
            WHERE tc.clustering_version = %s
            """,
            (version,),
        )
        points = [
            {
                "track_id": r[0],
                "name": r[1],
                "artist": r[2],
                "x": r[3],
                "y": r[4],
                "cluster": r[5],
            }
            for r in cur.fetchall()
        ]

        cur.execute(
            """
            SELECT cluster_id, name, description, size, centroid_x, centroid_y
            FROM clusters
            WHERE clustering_version = %s
            ORDER BY cluster_id
            """,
            (version,),
        )
        clusters = [
            {
                "cluster": r[0],
                "name": r[1],
                "description": r[2],
                "size": r[3],
                "centroid_x": r[4],
                "centroid_y": r[5],
            }
            for r in cur.fetchall()
        ]

    if not points:
        raise HTTPException(status_code=404, detail=f"无 clustering_version={version} 的地图数据")

    return {"version": version, "points": points, "clusters": clusters}


@router.get("/tracks/{track_id}/neighbors")
def track_neighbors(track_id: str, k: int = Query(default=8, ge=1, le=30)):
    """CLAP 余弦最近邻（曲库内，排除自己）。similarity = 1 - cosine_distance。"""
    with conn_ctx() as conn, conn.cursor() as cur:
        # 种子歌必须有 embedding
        cur.execute("SELECT 1 FROM track_embeddings WHERE track_id = %s", (track_id,))
        if cur.fetchone() is None:
            raise HTTPException(status_code=404, detail=f"track {track_id} 无 embedding")

        # 标量子查询取种子向量（只算一次），ORDER BY <=> 走 HNSW 索引
        cur.execute(
            """
            SELECT t.track_id, t.name, t.artists[1],
                   1 - (e.embedding <=> (
                       SELECT embedding FROM track_embeddings WHERE track_id = %(seed)s
                   )) AS similarity
            FROM track_embeddings e
            JOIN tracks t USING (track_id)
            WHERE t.in_liked_songs = TRUE AND t.excluded = FALSE
              AND e.track_id <> %(seed)s
            ORDER BY e.embedding <=> (
                SELECT embedding FROM track_embeddings WHERE track_id = %(seed)s
            )
            LIMIT %(k)s
            """,
            {"seed": track_id, "k": k},
        )
        neighbors = [
            {"track_id": r[0], "name": r[1], "artist": r[2], "similarity": float(r[3])}
            for r in cur.fetchall()
        ]

    return {"track_id": track_id, "neighbors": neighbors}
