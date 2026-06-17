"""用户画像构建器（facade）。

聚合 src/services/memory/ 的多个 view 输出，形成给 LLM prompt 友好的
`UserProfile` 对象。recommend_for_me / recommend_like Step 8 都会用。

详见 docs/recommend_workflow.md §5（2026-06-04 重写版）。

# 与 memory 模块的关系

本模块**不**重新实现 SQL；除了 dislike 集合需要本模块加一条 SQL，其它
全部转发到 memory 现成 view：
    - get_recent_summary()       — 短期聚合（top_artists / top_genres / 4 轴 / hours）
    - compute_user_taste_vector() — 长期 centroid（含动态 fatigue 权重 + recency decay）

# None 兜底

任一前置 view 返回 None → get_user_profile 返回 None。调用方（recommend_for_me）
负责友好返回"数据还不够"。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from src.db.connection import conn_ctx
from src.services.memory import compute_user_taste_vector, get_recent_summary

log = logging.getLogger(__name__)

# centroid 用 30 天 tau —— 长期画像的概念，与 window_days（短期聚合窗口）解耦
_CENTROID_TAU_DAYS = 30.0


@dataclass
class UserProfile:
    """聚合用户画像。recommend_* 工具的 prompt + 重排都依赖它。"""

    # ---- 给 LLM prompt 用（"懂你"的话术依据）----
    top_artists: list[tuple[str, int]]
    top_genres: list[tuple[str, int]]
    top_completed_tracks: list[str]
    derived_vibe_label: Optional[str]
    avg_warmth: Optional[float]
    avg_density: Optional[float]
    avg_tension: Optional[float]
    avg_brightness: Optional[float]
    active_hours: list[int]
    recent_disliked_tracks: list[str]   # 近期 5 个 dislike 的 "Artist — Title"

    # ---- 给重排 / pipeline 过滤用 ----
    centroid_embedding: np.ndarray      # (512,) L2 归一化
    disliked_track_ids: set[str]        # 全集合（hard filter 用）

    # ---- meta ----
    sample_count: int
    window_days: int

    # ---- Phase 3 后填，现在空 ----
    cluster_distribution: dict[str, float] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Dislike 查询（memory 没现成 view）
# ---------------------------------------------------------------------------
def _query_disliked(limit_recent: int = 5) -> tuple[set[str], list[str]]:
    """返回 (全 dislike 集合, 近期 N 个歌名)。

    全集合 = user_events.action='dislike' ∪ tracks.excluded=TRUE，用于 hard filter。
    近期 N 个歌名 = 仅 user_events.dislike，按 created_at 倒序去重，用于 prompt。
    """
    with conn_ctx() as conn, conn.cursor() as cur:
        # 全集合
        cur.execute(
            """
            SELECT DISTINCT track_id FROM (
                SELECT track_id FROM user_events WHERE action = 'dislike'
                UNION
                SELECT track_id FROM tracks WHERE excluded = TRUE
            ) u
            """
        )
        full_set: set[str] = {row[0] for row in cur.fetchall()}

        # 近期 N 个口头 dislike 歌名（按 track 去重 + 时间倒序）
        cur.execute(
            """
            WITH latest AS (
                SELECT
                    ue.track_id,
                    MAX(ue.created_at) AS last_dislike_at
                FROM user_events ue
                WHERE ue.action = 'dislike'
                GROUP BY ue.track_id
            )
            SELECT
                COALESCE(t.artists[1], '?') || ' — ' || t.name AS label
            FROM latest l
            JOIN tracks t ON t.track_id = l.track_id
            ORDER BY l.last_dislike_at DESC
            LIMIT %s
            """,
            (limit_recent,),
        )
        recent_names: list[str] = [row[0] for row in cur.fetchall()]

    return full_set, recent_names


# ---------------------------------------------------------------------------
# 聚类分布（Phase 3 后启用）—— 近 window_days 内播放落在各簇的占比
# ---------------------------------------------------------------------------
def _query_cluster_distribution(window_days: int) -> dict[str, float]:
    """近 window_days 播放按簇名聚合的占比 {簇名: pct}。无地图/无播放则空字典。

    用当前生效的 clustering_version（clusters 表最新一版）。
    """
    with conn_ctx() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT clustering_version FROM clusters ORDER BY created_at DESC LIMIT 1"
        )
        row = cur.fetchone()
        if row is None:
            return {}
        version = row[0]

        cur.execute(
            """
            SELECT c.name, COUNT(*)::real / SUM(COUNT(*)) OVER () AS pct
            FROM play_history h
            JOIN track_clusters tc
              ON tc.track_id = h.track_id AND tc.clustering_version = %(ver)s
            JOIN clusters c
              ON c.cluster_id = tc.cluster_id AND c.clustering_version = %(ver)s
            WHERE h.started_at > NOW() - make_interval(days => %(days)s)
              AND c.name IS NOT NULL
            GROUP BY c.name
            ORDER BY pct DESC
            """,
            {"ver": version, "days": window_days},
        )
        return {name: float(pct) for name, pct in cur.fetchall()}


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------
def get_user_profile(window_days: int = 7) -> Optional[UserProfile]:
    """聚合 memory 的多个 view 成单一 UserProfile。

    Args:
        window_days: 短期聚合的窗口（top_artists / 4 轴均值等）。
            centroid 的衰减常数（tau）单独硬编码为 30 天，不受此参数影响。

    Returns:
        None：summary 或 taste_vector 任一前置不足时返回 None。
    """
    summary = get_recent_summary(days=window_days)
    if summary is None:
        log.debug("user_profile: recent_summary=None（数据不足）")
        return None

    taste = compute_user_taste_vector(tau_days=_CENTROID_TAU_DAYS)
    if taste is None:
        log.debug("user_profile: taste_vector=None（事件不足或退化）")
        return None
    centroid, _meta = taste

    disliked_set, recent_disliked_names = _query_disliked(limit_recent=5)
    cluster_dist = _query_cluster_distribution(window_days)

    return UserProfile(
        top_artists=summary.top_artists,
        top_genres=summary.top_genres,
        top_completed_tracks=summary.top_completed_tracks,
        derived_vibe_label=summary.derived_vibe_label,
        avg_warmth=summary.avg_warmth,
        avg_density=summary.avg_density,
        avg_tension=summary.avg_tension,
        avg_brightness=summary.avg_brightness,
        active_hours=summary.active_hours,
        recent_disliked_tracks=recent_disliked_names,
        centroid_embedding=centroid,
        disliked_track_ids=disliked_set,
        sample_count=summary.sample_count,
        window_days=window_days,
        cluster_distribution=cluster_dist,
    )


# ---------------------------------------------------------------------------
# Prompt 渲染
# ---------------------------------------------------------------------------
def format_for_prompt(profile: Optional[UserProfile]) -> str:
    """渲染成 LLM prompt 用的画像块。None 时返回空串。

    格式与 memory.format_for_prompt 风格一致，加上 4 轴数值 + dislike 行。
    """
    if profile is None:
        return ""

    lines = [
        f"# 用户画像（近 {profile.window_days} 天，共 {profile.sample_count} 次播放）"
    ]

    if profile.top_artists:
        names = ", ".join(name for name, _ in profile.top_artists)
        lines.append(f"  - 常听艺人：{names}")

    if profile.top_genres:
        gs = ", ".join(g for g, _ in profile.top_genres)
        lines.append(f"  - 风格倾向：{gs}")

    if profile.derived_vibe_label and profile.avg_warmth is not None:
        lines.append(
            f"  - 质感偏好：{profile.derived_vibe_label}"
            f"（CLAP 4 轴 W={profile.avg_warmth:.2f}"
            f" D={profile.avg_density:.2f}"
            f" T={profile.avg_tension:.2f}"
            f" B={profile.avg_brightness:.2f}）"
        )

    if profile.top_completed_tracks:
        completed = "、".join(f"《{t}》" for t in profile.top_completed_tracks[:5])
        lines.append(f"  - 完整播完前 5：{completed}")

    if profile.active_hours:
        hours_str = ", ".join(f"{h}:00" for h in profile.active_hours)
        lines.append(f"  - 活跃时段：{hours_str}")

    if profile.recent_disliked_tracks:
        dis = ", ".join(profile.recent_disliked_tracks)
        lines.append(f"  - 近期不喜欢：{dis}")

    if profile.cluster_distribution:
        cd_items = sorted(
            profile.cluster_distribution.items(), key=lambda kv: -kv[1]
        )[:3]
        cd_str = ", ".join(f"{name} {pct:.0%}" for name, pct in cd_items)
        lines.append(f"  - 聚类分布：{cd_str}")

    return "\n".join(lines)
