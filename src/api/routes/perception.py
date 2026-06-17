"""感知轴端点。

GET /api/perception/query?text=...
    把任意 query 文本投影到 4 个 CLAP 派生轴 (warmth/density/tension/brightness)。
    前端 PerceptionGauges 用来显示「当前 session 的感知画像」。

GET /api/perception/track/{track_id}
    取某首歌的 4 轴 score。
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from src.api.perception import encode_query_vibe, fetch_track_perception

router = APIRouter()


@router.get("/perception/query")
def perception_query(text: str = Query(min_length=1, max_length=500)):
    """把 query 文本投影到 4 轴。"""
    return {"query": text, "axes": encode_query_vibe(text)}


@router.get("/perception/track/{track_id}")
def perception_track(track_id: str):
    result = fetch_track_perception([track_id])
    if track_id not in result:
        raise HTTPException(status_code=404, detail=f"track {track_id} 无 perception 数据")
    return {"track_id": track_id, "axes": result[track_id]}
