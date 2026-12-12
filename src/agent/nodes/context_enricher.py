"""上下文增强节点，与意图识别并行准备本轮上下文和推荐状态。

目前注入：
- 当前时间 + 时段描述（凌晨 / 深夜 / 上午 ...）
- Spotify 当前播放状态
- 近 7 天画像（Phase 4.3 Step 2：常听艺人 / 风格 / 4 轴质感 / 活跃时段）
- session_played_ids / session_recommended_ids 不在这里读，工具内部通过
  contextvar + build_exclusion_set 取（Phase 4.3 Step 1）

近期画像由数据库读取，带 5 分钟缓存。
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime

from src.agent.state import DJState
from src.services.memory import get_recent_summary

log = logging.getLogger(__name__)
_RECENT_SUMMARY_TIMEOUT_SECONDS = 0.75


def _day_phase(hour: int) -> str:
    if hour < 5:
        return "凌晨"
    if hour < 11:
        return "上午"
    if hour < 14:
        return "中午"
    if hour < 18:
        return "下午"
    if hour < 22:
        return "晚上"
    return "深夜"


async def context_enricher(_state: DJState) -> dict:
    from src.agent.now_playing import fetch_now_playing

    now = datetime.now()
    enriched: dict = {
        "now_iso": now.isoformat(timespec="minutes"),
        "hour": now.hour,
        "day_phase": _day_phase(now.hour),
    }

    now_playing, summary = await asyncio.gather(
        fetch_now_playing(),
        asyncio.wait_for(
            asyncio.to_thread(get_recent_summary, days=7),
            timeout=_RECENT_SUMMARY_TIMEOUT_SECONDS,
        ),
        return_exceptions=True,
    )
    if isinstance(now_playing, BaseException):
        log.warning("fetch_now_playing 失败，跳过在播注入: %s", now_playing)
        now_playing = None
    enriched["now_playing"] = now_playing

    if isinstance(summary, BaseException):
        log.warning("get_recent_summary 失败，跳过画像注入: %r", summary)
    elif summary is not None:
        enriched["recent_summary"] = summary

    # 每轮重置反思和候选状态，避免上一轮数据影响本轮判断。
    return {
        "enriched_context": enriched,
        "reflection_count": 0,
        "reflection_note": "",
        "reflection_action": "ok",
        "reflection_retry": None,
        "quality_reports": [],
        "revised_query": None,
        "candidates": [],
        "track_clarification": None,
    }
