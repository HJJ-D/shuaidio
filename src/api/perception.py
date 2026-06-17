"""感知轴 (CLAP 派生 4 轴) 的运行时辅助。

两个用途：
1. enrich_candidates_with_perception() — 给 SSE 候选补 4 轴 score
2. encode_query_vibe() — 把用户 query 投影到 4 轴，给前端 PerceptionGauges 显示
   "当前 session 的感知画像"

axes 向量在进程启动时加载（lifespan），避免每次请求 IO。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.db.connection import conn_ctx

ROOT = Path(__file__).resolve().parents[2]
AXES_VERSION = "v1"
_AXES_PATH = ROOT / "data" / f"perception_axes_{AXES_VERSION}.npz"

AXIS_NAMES = ["warmth", "density", "tension", "brightness"]

# 全局缓存
_axes: dict[str, np.ndarray] | None = None
_norm_stats: dict[str, tuple[float, float]] | None = None  # axis -> (lo, hi) raw range


def load_axes() -> dict[str, np.ndarray]:
    """启动时调用一次。返回 4 个轴的单位方向向量。"""
    global _axes
    if _axes is not None:
        return _axes
    if not _AXES_PATH.exists():
        raise FileNotFoundError(
            f"未找到 {_AXES_PATH}。请先跑 scripts/compute_perception_axes.py。"
        )
    data = np.load(_AXES_PATH)
    _axes = {name: data[name].astype(np.float32) for name in AXIS_NAMES}
    return _axes


def load_norm_stats() -> dict[str, tuple[float, float]]:
    """从 DB 反推 minmax 归一化的 raw 范围 —— 用 track_perception 表里
    已存的归一化值反推不现实，所以这里**重新算一次** raw 范围（用全部 embedding）。
    成本：单次 ~50ms。第一次调用时缓存。

    为什么需要：query encode 出来的 raw_score 必须和 track 时用的同一个 minmax
    才能可比，否则 query 的轴值和 candidate 的轴值不在同一尺度。
    """
    global _norm_stats
    if _norm_stats is not None:
        return _norm_stats

    axes = load_axes()
    # 只用曲库内 embedding 算归一化范围（与 search_by_vibe 一致），否则 recommend_like
    # 累积的曲库外 embedding 会让 query 投影的尺度漂移（见 docs/CODE_REVIEW.md F1）。
    # 曲库 = 当前 Liked Songs 成员（in_liked_songs=TRUE），2026-06-06 由 source 过滤改。
    sql = """
        SELECT e.embedding
        FROM track_embeddings e
        JOIN tracks t USING (track_id)
        WHERE t.in_liked_songs = TRUE
    """
    with conn_ctx() as conn, conn.cursor() as cur:
        cur.execute(sql)
        embs = np.asarray([np.asarray(row[0], dtype=np.float32) for row in cur.fetchall()])

    # L2 normalize 每个 embedding
    norms = np.linalg.norm(embs, axis=1, keepdims=True).clip(min=1e-8)
    embs = embs / norms

    stats = {}
    for name, axis_vec in axes.items():
        raw = embs @ axis_vec
        stats[name] = (float(raw.min()), float(raw.max()))
    _norm_stats = stats
    return _norm_stats


def encode_query_vibe(query_text: str) -> dict[str, float]:
    """把 query 字符串投影到 4 轴。

    用 CLAP text encoder（agent 的 search_by_vibe 用的同一个 encoder 单例）。
    """
    from src.agent.tools import get_encoder

    encoder = get_encoder()
    text_emb = encoder.encode_text([query_text])[0]
    text_emb = text_emb / max(float(np.linalg.norm(text_emb)), 1e-8)

    axes = load_axes()
    stats = load_norm_stats()

    out: dict[str, float] = {}
    for name, axis_vec in axes.items():
        raw = float(np.dot(text_emb, axis_vec))
        lo, hi = stats[name]
        span = max(hi - lo, 1e-6)
        clipped = (raw - lo) / span
        out[name] = float(max(0.0, min(1.0, clipped)))
    return out


def fetch_track_perception(track_ids: list[str]) -> dict[str, dict[str, float]]:
    """批量查 N 首歌的 4 轴 score。"""
    if not track_ids:
        return {}
    sql = """
        SELECT track_id, warmth, density, tension, brightness
        FROM track_perception
        WHERE track_id = ANY(%s);
    """
    with conn_ctx() as conn, conn.cursor() as cur:
        cur.execute(sql, (track_ids,))
        rows = cur.fetchall()

    return {
        tid: {"warmth": float(w), "density": float(d), "tension": float(t), "brightness": float(b)}
        for (tid, w, d, t, b) in rows
    }


def fetch_track_metadata(track_ids: list[str]) -> dict[str, dict]:
    """批量查 N 首歌的展示用元数据（duration_ms + 4 轴 perception）。

    一次 LEFT JOIN 避免前端拿候选时跑两次 SQL。track_perception 缺数据
    （比如新加入但还没跑 compute_perception_axes.py）时 perception 字段为 None。
    """
    if not track_ids:
        return {}
    sql = """
        SELECT t.track_id, t.duration_ms,
               p.warmth, p.density, p.tension, p.brightness
        FROM tracks t
        LEFT JOIN track_perception p USING (track_id)
        WHERE t.track_id = ANY(%s);
    """
    with conn_ctx() as conn, conn.cursor() as cur:
        cur.execute(sql, (track_ids,))
        rows = cur.fetchall()

    out: dict[str, dict] = {}
    for tid, dur, w, d, t, b in rows:
        entry: dict = {"duration_ms": int(dur) if dur is not None else None}
        if w is not None:
            entry["perception"] = {
                "warmth": float(w),
                "density": float(d),
                "tension": float(t),
                "brightness": float(b),
            }
        else:
            entry["perception"] = None
        out[tid] = entry
    return out


def enrich_candidates_with_perception(candidates: list[dict]) -> list[dict]:
    """给 candidates 列表里每个 dict 加上 'perception' 和 'duration_ms' 字段。

    输入：[{"track_id": "...", "name": "...", "artist": "...", "similarity": 0.86}, ...]
    输出：同上 + perception (4 float 或 null) + duration_ms (int 或 null)

    名字保留 *_with_perception 是历史原因 —— 实际它现在也补 duration_ms。
    """
    if not candidates:
        return candidates
    ids = [c["track_id"] for c in candidates]
    meta_map = fetch_track_metadata(ids)
    out = []
    for c in candidates:
        enriched = dict(c)
        meta = meta_map.get(c["track_id"]) or {}
        enriched["perception"] = meta.get("perception")
        enriched["duration_ms"] = meta.get("duration_ms")
        out.append(enriched)
    return out
