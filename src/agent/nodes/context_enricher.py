"""上下文增强节点 — 在 planner 之前注入"agent 应该知道但用户没说"的信号。

目前注入：
- 当前时间 + 时段描述（凌晨 / 深夜 / 上午 ...）
- 近 7 天画像（Phase 4.3 Step 2：常听艺人 / 风格 / 4 轴质感 / 活跃时段）
- session_played_ids / session_recommended_ids 不在这里读，工具内部通过
  contextvar + build_exclusion_set 取（Phase 4.3 Step 1）

这个节点不调 LLM，是纯 Python，所以非常便宜（recent_summary 自带 5min 缓存）。
"""

from __future__ import annotations

import logging
from datetime import datetime

from src.agent.state import DJState
from src.services.memory import get_recent_summary

log = logging.getLogger(__name__)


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


async def context_enricher(state: DJState) -> dict:
    now = datetime.now()
    enriched: dict = {
        "now_iso": now.isoformat(timespec="minutes"),
        "hour": now.hour,
        "day_phase": _day_phase(now.hour),
    }

    # 当前在播歌曲（让 planner 能基于"在播"决策，如"放点和这首类似的"）。
    # 注：聊天路径绕过本节点，那条路径由 responder 自己现查。
    try:
        from src.agent.now_playing import fetch_now_playing

        now_playing = await fetch_now_playing()
    except Exception as e:  # noqa: BLE001
        log.warning("fetch_now_playing 失败，跳过在播注入: %s", e)
        now_playing = None
    if now_playing is not None:
        enriched["now_playing"] = now_playing

    # 近 7 天画像（样本不足 / DB 异常时静默降级为 None，agent 走兜底）
    try:
        summary = get_recent_summary(days=7)
    except Exception as e:  # noqa: BLE001
        log.warning("get_recent_summary 失败，跳过画像注入: %s", e)
        summary = None
    if summary is not None:
        enriched["recent_summary"] = summary

    # 累积本次会话画像（artist / vibe / 轮次）。此节点在 intent_router 之后跑，
    # 所以 pending_request 已写好，可据它增量更新。纯 Python，便宜（无 LLM）。
    from src.agent.session_context import update_session_context

    session_context = update_session_context(
        state.get("session_context"), state.get("pending_request")
    )

    # 每轮重置反思 / 候选状态（上一轮的残留会污染 planner/reflector 判断）。
    # **不**重置 session_played_ids / session_recommended_ids / pending_request /
    # session_context — 它们是跨轮累积/由别的节点拥有的（§3.1 + 多轮上下文 §2.B/§2.D）。
    return {
        "enriched_context": enriched,
        "session_context": session_context,
        "reflection_count": 0,
        "reflection_note": "",
        "reflection_action": "ok",
        "revised_query": None,
        "candidates": [],
    }
