"""长期用户口味向量（中期-Long 视图层）。

详见 docs/memory_system.md §5 + §6。

# 关键设计

- 不存储 user_taste_vector 字段，每次现算（view-based）
- 信号源：play_history + user_events 全量（详见 weights.py 的权重表）
- 时间衰减：exp(-age_days / tau_days)，默认 tau=30 天
- 窗口：max(3τ, 30) 天（3τ 外的权重 < 5% 可忽略）
- L2 归一化输出
- 进程内 30min 缓存

# 用途

仅 recommend_for_me 工具会读这个向量（Phase 5+，目前没接）。**不**进任何
节点 prompt（避免 LLM 直接看 512-d 数字）。
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

import numpy as np
from psycopg2.extras import execute_values  # noqa: F401  保留以备未来批量

from src.db.connection import conn_ctx
from src.services.memory.weights import (
    play_event_weight,
    recency_decay,
    user_event_weight,
)

log = logging.getLogger(__name__)

MIN_SAMPLES = 10
EMBEDDING_DIM = 512
_TTL_SECONDS = 1800.0  # 30 min
_NORM_EPSILON = 1e-8


@dataclass
class TasteVectorMeta:
    """诊断 / 监控用元数据。"""

    sample_count: int              # 真正贡献向量的 event 数（有 embedding 的）
    effective_weight_sum: float    # Σ|weight × decay|（信号强度）
    weighted_track_count: int      # 涉及的 unique track 数
    tau_days: float
    window_days: int
    skipped_no_embedding: int      # 因无 CLAP embedding 被丢的 event 数


_cache: dict[float, tuple[float, Optional[tuple[np.ndarray, TasteVectorMeta]]]] = {}
_lock = threading.Lock()


# ---------------------------------------------------------------------------
# SQL helpers
# ---------------------------------------------------------------------------
def _query_play_events(conn, since: datetime) -> list[tuple[str, float, float]]:
    """返回 [(track_id, completion_ratio, age_days)]。"""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT
                track_id,
                completion_ratio,
                EXTRACT(EPOCH FROM (NOW() - started_at)) / 86400.0
            FROM play_history
            WHERE started_at >= %s
              AND completion_ratio IS NOT NULL
            """,
            (since,),
        )
        return [(r[0], float(r[1]), float(r[2])) for r in cur.fetchall()]


def _query_user_events(conn, since: datetime) -> list[tuple[str, str, float]]:
    """返回 [(track_id, action, age_days)]，只取 like/unlike/dislike。"""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT
                track_id,
                action,
                EXTRACT(EPOCH FROM (NOW() - created_at)) / 86400.0
            FROM user_events
            WHERE created_at >= %s
              AND action IN ('like', 'unlike', 'dislike')
            """,
            (since,),
        )
        return [(r[0], r[1], float(r[2])) for r in cur.fetchall()]


def _query_historical_means(conn, track_ids: list[str]) -> dict[str, float]:
    """每个 track 的全部历史 AVG(completion_ratio)。

    不限窗口（用全部历史），让动态早跳判定基于稳定的长期信号。
    """
    if not track_ids:
        return {}
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT track_id, AVG(completion_ratio)::float
            FROM play_history
            WHERE track_id = ANY(%s)
              AND completion_ratio IS NOT NULL
            GROUP BY track_id
            """,
            (track_ids,),
        )
        return {row[0]: float(row[1]) for row in cur.fetchall()}


def _query_embeddings(conn, track_ids: list[str]) -> dict[str, np.ndarray]:
    """批量查 track_id → embedding。"""
    if not track_ids:
        return {}
    with conn.cursor() as cur:
        cur.execute(
            "SELECT track_id, embedding FROM track_embeddings WHERE track_id = ANY(%s)",
            (track_ids,),
        )
        # pgvector 已通过 register_vector 自动反序列化为 ndarray
        return {row[0]: np.asarray(row[1], dtype=np.float64) for row in cur.fetchall()}


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def _compute(
    tau_days: float,
    since: datetime,
    window_days: int,
) -> Optional[tuple[np.ndarray, TasteVectorMeta]]:
    """实际计算（无缓存）。返回 None = 样本不足 / 退化。"""
    with conn_ctx() as conn:
        plays = _query_play_events(conn, since)
        ues = _query_user_events(conn, since)

        if not plays and not ues:
            log.debug("taste_vector: 窗口内无事件")
            return None

        track_ids = list({tid for tid, *_ in plays} | {tid for tid, *_ in ues})
        hist_means = _query_historical_means(conn, track_ids)
        embeddings = _query_embeddings(conn, track_ids)

    # 累加
    acc = np.zeros(EMBEDDING_DIM, dtype=np.float64)
    eff_weight_sum = 0.0
    sample_count = 0
    contrib_tracks: set[str] = set()
    skipped_no_emb = 0

    for tid, completion, age in plays:
        emb = embeddings.get(tid)
        if emb is None:
            skipped_no_emb += 1
            continue
        raw = play_event_weight(completion, hist_means.get(tid))
        if raw == 0.0:
            continue
        w = raw * recency_decay(age, tau_days)
        acc += w * emb
        eff_weight_sum += abs(w)
        sample_count += 1
        contrib_tracks.add(tid)

    for tid, action, age in ues:
        emb = embeddings.get(tid)
        if emb is None:
            skipped_no_emb += 1
            continue
        raw = user_event_weight(action)
        if raw == 0.0:
            continue
        w = raw * recency_decay(age, tau_days)
        acc += w * emb
        eff_weight_sum += abs(w)
        sample_count += 1
        contrib_tracks.add(tid)

    if sample_count < MIN_SAMPLES:
        log.debug("taste_vector: %d 条 < %d 阈值，None", sample_count, MIN_SAMPLES)
        return None

    norm = float(np.linalg.norm(acc))
    if norm < _NORM_EPSILON:
        log.warning("taste_vector: norm=%.2e 退化（正负完全抵消），None", norm)
        return None

    vector = (acc / norm).astype(np.float32)
    meta = TasteVectorMeta(
        sample_count=sample_count,
        effective_weight_sum=eff_weight_sum,
        weighted_track_count=len(contrib_tracks),
        tau_days=tau_days,
        window_days=window_days,
        skipped_no_embedding=skipped_no_emb,
    )
    return vector, meta


def compute_user_taste_vector(
    *,
    tau_days: float = 30.0,
    since: Optional[datetime] = None,
    force_refresh: bool = False,
) -> Optional[tuple[np.ndarray, TasteVectorMeta]]:
    """长期用户口味向量（L2 归一的 512-d float32）+ 元数据。

    Args:
        tau_days: 时间衰减常数。默认 30 天。
        since: 测试参数 — 覆盖窗口起点。生产代码**不传**，默认 NOW() - max(3τ, 30) 天。
            注意：传 since 时**不读不写缓存**（避免污染生产缓存）。
        force_refresh: 跳过缓存重新计算。

    Returns:
        (vector, meta) 或 None。None 情况：
            - 窗口内总样本（有效 weight）< MIN_SAMPLES
            - 向量 L2 norm < 1e-8（正负完全抵消的退化）
    """
    window_days = max(int(tau_days * 3), 30)
    use_cache = since is None and not force_refresh
    key = float(tau_days)

    if use_cache:
        with _lock:
            entry = _cache.get(key)
            if entry and time.time() - entry[0] < _TTL_SECONDS:
                return entry[1]

    if since is None:
        from datetime import timedelta

        since = datetime.now().astimezone() - timedelta(days=window_days)

    result = _compute(tau_days=tau_days, since=since, window_days=window_days)

    if use_cache:
        with _lock:
            _cache[key] = (time.time(), result)
    return result


def invalidate_cache() -> None:
    """测试 / 强制刷新用。"""
    with _lock:
        _cache.clear()
