"""近 7 天聚合画像（中期-B 视图层）。

详见 docs/memory_system.md §4。

不引入新表，全部从 play_history + tracks + artists + track_perception 现查。
进程内 LRU 5min TTL，单用户场景下绰绰有余。

# 设计要点

- 样本门槛：近 7 天 play_history 行数 < MIN_SAMPLES → 返回 None
  避免在 3-4 条数据上"假装懂你"
- top_artists / top_genres 都只看**主艺人**（artists[1] / artist_ids[1]），
  避免 feat 客串污染（"这是 Bon Iver 的歌"即使 feat 了别人）
- top_artists / top_genres 只算 completion_ratio >= 0.5 的播放（半听以上算偏好）
- 4 轴均值按 completion_ratio 加权（听得更全的歌权重更高）
- artists 表里没 genres 的 artist（Step 0 LLM 不认识的 10%）→ JOIN 时 unnest 出空，
  自动从 top_genres 排除。其他维度照常算
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field

from src.db.connection import conn_ctx
from src.services.memory.vibe_label import derive_vibe_label

log = logging.getLogger(__name__)

_TTL_SECONDS = 300.0
MIN_SAMPLES = 5


@dataclass
class RecentSummary:
    """近 N 天画像。所有字段在数据为空时降级为合理默认。"""

    sample_count: int                                           # 近 N 天 play_history 行数
    days: int
    top_artists: list[tuple[str, int]] = field(default_factory=list)   # [(artist, plays)] 最多 5
    top_genres: list[tuple[str, int]] = field(default_factory=list)    # [(genre, plays)] 最多 5
    top_completed_tracks: list[str] = field(default_factory=list)      # 完成率 >= 0.8 的 track name top 5
    completed_count: int = 0                                    # completion_ratio >= 0.9 的数量
    skipped_count: int = 0                                      # completion_ratio < 0.25 的数量
    avg_warmth: float | None = None
    avg_density: float | None = None
    avg_tension: float | None = None
    avg_brightness: float | None = None
    derived_vibe_label: str | None = None
    active_hours: list[int] = field(default_factory=list)       # 最常活跃 3 个小时段


_cache: dict[int, tuple[float, RecentSummary | None]] = {}
_lock = threading.Lock()


def _query_summary(conn, days: int) -> RecentSummary | None:
    """执行所有 SQL，返回 RecentSummary 或 None（样本不足）。"""
    interval = f"{int(days)} days"

    with conn.cursor() as cur:
        # 1. 总样本数 + 完成 / 早跳 计数（一个 query 拿三个数）
        cur.execute(
            """
            SELECT
                COUNT(*) AS total,
                COUNT(*) FILTER (WHERE completion_ratio >= 0.9) AS completed,
                COUNT(*) FILTER (WHERE completion_ratio < 0.25) AS skipped
            FROM play_history
            WHERE started_at >= NOW() - %s::interval
            """,
            (interval,),
        )
        total, completed, skipped = cur.fetchone()
        total = int(total or 0)

        if total < MIN_SAMPLES:
            log.debug("recent_summary: %d 条 < %d 阈值，返回 None", total, MIN_SAMPLES)
            return None

        # 2. top artists（主艺人 only）
        cur.execute(
            """
            SELECT t.artists[1] AS artist, COUNT(*) AS plays
            FROM play_history ph
            JOIN tracks t USING (track_id)
            WHERE ph.started_at >= NOW() - %s::interval
              AND COALESCE(ph.completion_ratio, 0) >= 0.5
              AND t.artists[1] IS NOT NULL
            GROUP BY artist
            ORDER BY plays DESC
            LIMIT 5
            """,
            (interval,),
        )
        top_artists = [(name, int(plays)) for name, plays in cur.fetchall()]

        # 3. top genres（通过主 artist_id 去 artists 表拿 genres）
        cur.execute(
            """
            SELECT unnest(a.genres) AS genre, COUNT(*) AS plays
            FROM play_history ph
            JOIN tracks t USING (track_id)
            JOIN artists a ON a.artist_id = t.artist_ids[1]
            WHERE ph.started_at >= NOW() - %s::interval
              AND COALESCE(ph.completion_ratio, 0) >= 0.5
            GROUP BY genre
            ORDER BY plays DESC
            LIMIT 5
            """,
            (interval,),
        )
        top_genres = [(g, int(plays)) for g, plays in cur.fetchall()]

        # 4. top completed tracks（完成率 >= 0.8 多次播放）
        cur.execute(
            """
            SELECT t.name, COUNT(*) AS plays
            FROM play_history ph
            JOIN tracks t USING (track_id)
            WHERE ph.started_at >= NOW() - %s::interval
              AND ph.completion_ratio >= 0.8
            GROUP BY ph.track_id, t.name
            ORDER BY plays DESC
            LIMIT 5
            """,
            (interval,),
        )
        top_completed = [name for name, _ in cur.fetchall()]

        # 5. 4 轴加权均值
        cur.execute(
            """
            SELECT
                SUM(tp.warmth     * ph.completion_ratio) / NULLIF(SUM(ph.completion_ratio), 0),
                SUM(tp.density    * ph.completion_ratio) / NULLIF(SUM(ph.completion_ratio), 0),
                SUM(tp.tension    * ph.completion_ratio) / NULLIF(SUM(ph.completion_ratio), 0),
                SUM(tp.brightness * ph.completion_ratio) / NULLIF(SUM(ph.completion_ratio), 0)
            FROM play_history ph
            JOIN track_perception tp USING (track_id)
            WHERE ph.started_at >= NOW() - %s::interval
              AND ph.completion_ratio IS NOT NULL
            """,
            (interval,),
        )
        w, d, t_, b = cur.fetchone()

        # 6. active hours
        cur.execute(
            """
            SELECT EXTRACT(HOUR FROM started_at)::int AS hr, COUNT(*) AS cnt
            FROM play_history
            WHERE started_at >= NOW() - %s::interval
            GROUP BY hr
            ORDER BY cnt DESC
            LIMIT 3
            """,
            (interval,),
        )
        active_hours = [int(hr) for hr, _ in cur.fetchall()]

    label = None
    if None not in (w, d, t_, b):
        label = derive_vibe_label(float(w), float(d), float(t_), float(b))

    return RecentSummary(
        sample_count=total,
        days=days,
        top_artists=top_artists,
        top_genres=top_genres,
        top_completed_tracks=top_completed,
        completed_count=int(completed or 0),
        skipped_count=int(skipped or 0),
        avg_warmth=float(w) if w is not None else None,
        avg_density=float(d) if d is not None else None,
        avg_tension=float(t_) if t_ is not None else None,
        avg_brightness=float(b) if b is not None else None,
        derived_vibe_label=label,
        active_hours=active_hours,
    )


def get_recent_summary(
    *, days: int = 7, force_refresh: bool = False
) -> RecentSummary | None:
    """近 N 天聚合画像。

    Returns:
        None：样本不足（< MIN_SAMPLES 条），调用方应跳过画像引用。
    """
    if not force_refresh:
        with _lock:
            cached = _cache.get(days)
            if cached:
                ts, val = cached
                if time.time() - ts < _TTL_SECONDS:
                    return val

    with conn_ctx() as conn:
        summary = _query_summary(conn, days)

    with _lock:
        _cache[days] = (time.time(), summary)
    return summary


def invalidate_cache() -> None:
    """测试 / 强制刷新用。"""
    with _lock:
        _cache.clear()


def format_for_prompt(summary: RecentSummary | None) -> str:
    """渲染成 planner / responder system prompt 用的块。None 时返回空串。"""
    if summary is None:
        return ""
    lines = [f"# 最近 {summary.days} 天画像（共 {summary.sample_count} 次播放）"]

    if summary.top_artists:
        names = ", ".join(name for name, _ in summary.top_artists)
        lines.append(f"  - 常听艺人：{names}")

    if summary.top_genres:
        gs = ", ".join(g for g, _ in summary.top_genres)
        lines.append(f"  - 风格倾向：{gs}")

    if summary.derived_vibe_label:
        lines.append(
            f"  - 质感偏好：{summary.derived_vibe_label}（CLAP 派生 4 轴）"
        )

    lines.append(
        f"  - 完整播完 {summary.completed_count} 首 / 早跳 {summary.skipped_count} 首"
    )

    if summary.active_hours:
        hours_str = ", ".join(f"{h}:00" for h in summary.active_hours)
        lines.append(f"  - 活跃时段：{hours_str}")

    return "\n".join(lines)
