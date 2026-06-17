"""近 24h 早跳冷却列表（中期-A 视图层）。

§3.2: 用户因为"听腻 / 当下场景不对"早跳的歌，24h 内不再推。

数据源：play_history（SDK 唯一 writer 写入），无论 trigger 是 agent / Queue 点击 /
        手机端切歌，都会被记录。所以本视图是真正的"全局观测"。

不同于 tracks.excluded：
- excluded=TRUE 是永久硬屏蔽（dislike / remove_from_library）
- 本视图是 24h 自动过期，仅影响推荐召回

进程内 60s 缓存：1 分钟内多次 agent 调用复用同一份结果。同一首歌 60s 跨度
不可能反复早跳又被推（一首歌 >3 分钟），所以 60s 的 staleness 在用户感知层零成本。
"""

from __future__ import annotations

import logging
import threading
import time

from src.db.connection import conn_ctx

log = logging.getLogger(__name__)

_TTL_SECONDS = 60.0
_DEFAULT_WINDOW_HOURS = 24
_DEFAULT_EARLY_SKIP_THRESHOLD = 0.25

_cache_ts: float = 0.0
_cache_ids: frozenset[str] = frozenset()
_lock = threading.Lock()


def get_recent_skipped_ids(
    *,
    hours: int = _DEFAULT_WINDOW_HOURS,
    threshold: float = _DEFAULT_EARLY_SKIP_THRESHOLD,
    force_refresh: bool = False,
) -> frozenset[str]:
    """返回近 N 小时内 completion_ratio < threshold 的 distinct track_id 集合。

    Args:
        hours: 窗口，默认 24。
        threshold: 早跳判定阈值，默认 0.25。
        force_refresh: 跳过缓存强制查 DB（smoke 测试用）。
    """
    global _cache_ts, _cache_ids

    if not force_refresh:
        with _lock:
            now = time.time()
            if now - _cache_ts < _TTL_SECONDS and _cache_ids is not None:
                # 默认参数命中缓存。非默认参数也复用（语义近似，不为参数多套缓存）
                return _cache_ids

    sql = """
        SELECT DISTINCT track_id
        FROM play_history
        WHERE started_at >= NOW() - (%s || ' hours')::interval
          AND completion_ratio IS NOT NULL
          AND completion_ratio < %s
    """
    with conn_ctx() as conn, conn.cursor() as cur:
        cur.execute(sql, (str(hours), threshold))
        ids = frozenset(row[0] for row in cur.fetchall())

    with _lock:
        _cache_ts = time.time()
        _cache_ids = ids

    log.debug("cooldown: %d tracks skipped within %dh", len(ids), hours)
    return ids


def invalidate_cache() -> None:
    """显式清缓存（测试用 / 强制刷新场景）。"""
    global _cache_ts, _cache_ids
    with _lock:
        _cache_ts = 0.0
        _cache_ids = frozenset()
