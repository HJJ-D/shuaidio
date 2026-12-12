"""工具执行节点 — 在执行 destructive tool 前用 interrupt() 拦截等用户确认。

# HITL 协议

destructive tool（见 src/agent/tools.py 的 DESTRUCTIVE_TOOLS）在执行前，
节点会调 `interrupt(payload)` 暂停图。payload 结构：

    {
      "type": "tool_confirmation",
      "tool": "remove_from_library",
      "args": {"track_id": "..."},
      "summary": "确认要从 Liked Songs 删除 <artist — title> 吗？",
    }

前端收到 SSE `interrupt` 事件后弹 dialog；用户点确认 / 取消，调
`POST /api/chat/resume` 触发后端用 `Command(resume={"approved": bool, "reason": str?})`
继续。

LangGraph 在节点恢复时**会重跑整个节点函数**，并按 interrupt 调用顺序返回 resume 值，
所以先收齐本批确认，再执行工具，避免恢复时重复已经执行的动作。

# checkpointer 依赖

interrupt() 必须配合 checkpointer 才能保留中断状态。本项目用 PostgresSaver，
启动时在 src/api/main.py lifespan 里挂载。
"""

from __future__ import annotations

import logging
import sys
from typing import Any, Optional

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.runnables.config import var_child_runnable_config
from langgraph.types import interrupt

from src.agent.candidates import parse_candidates
from src.agent.playback_state import get_now_playing
from src.agent.quality import (
    build_quality_report,
    latest_details,
    reset_quality_detail_sink,
    set_quality_detail_sink,
)
from src.agent.state import DJState
from src.agent.state_context import reset_current_state, set_current_state
from src.agent.tools import ALL_TOOLS, DESTRUCTIVE_TOOLS
from src.retry import is_transient_error

log = logging.getLogger(__name__)

_TOOL_BY_NAME = {t.name: t for t in ALL_TOOLS}

# 中期-A session 去重相关（详见 docs/memory_system.md §3.1）
# - _RECOMMEND_TOOLS：输出候选列表的工具，解析后入 session_recommended_ids
# - _PLAY_TOOLS：触发播放的工具，通过 _now_playing 前后对比抓 track_id 入 session_played_ids
_RECOMMEND_TOOLS: set[str] = {
    "search_by_vibe",
    "discover_by_vibe",
    "deep_discover",
    "pick_random_from_library",
    "recommend_like",
    "recommend_for_me",
    "list_by_artist",
}
_PLAY_TOOLS: set[str] = {"play_song", "play_track_by_name"}
_SESSION_CAP: int = 50


def _append_capped(lst: list[str], new_ids, cap: int) -> list[str]:
    """把 new_ids 追加到 lst 末尾（保留首次出现顺序），去重 + FIFO cap。

    返回新 list（caller 自己 assign）。
    """
    cleaned = [i for i in new_ids if i]
    if not cleaned:
        return lst
    new_set = set(cleaned)
    # 已在 lst 里的同 id 先剔除（让它们以"最近一次"的位置出现）
    result = [x for x in lst if x not in new_set]
    appended: set[str] = set()
    for i in cleaned:
        if i not in appended:
            result.append(i)
            appended.add(i)
    if len(result) > cap:
        result = result[-cap:]
    return result


def _tc_field(tc: Any, key: str, default=None):
    """tool_call 在不同 provider 下可能是 dict 也可能是对象，统一取字段。"""
    if isinstance(tc, dict):
        return tc.get(key, default)
    return getattr(tc, key, default)


def _summarize(tool_name: str, args: dict[str, Any]) -> str:
    """给前端 dialog 用的一句话摘要。"""
    if tool_name == "remove_from_library":
        tid = (args or {}).get("track_id", "?")
        # 尝试取本地元数据让 dialog 更可读
        try:
            from src.agent.tools import _lookup_track

            name, artist = _lookup_track(str(tid))
            if name:
                label = f"{artist} — {name}" if artist else name
                return f"确认要从 Spotify Liked Songs 永久删除「{label}」吗？"
        except Exception:
            pass
        return f"确认要从 Spotify Liked Songs 永久删除 track {tid} 吗？"
    return f"确认执行 {tool_name}({args})？"


async def _run_tool(name: str, args: dict[str, Any]) -> str:
    """异步执行单个工具。

    用 `ainvoke` 而不是 `invoke`：langchain Tool 的 ainvoke 对 sync 工具会自动
    在线程池里跑，对 async 工具直接 await — 一份代码兼容两种。这是 Phase 4.2c
    Step 1 引入 async tool（recommend_like 内部走 asyncio.gather）后的统一接口。
    """
    tool = _TOOL_BY_NAME.get(name)
    if tool is None:
        return f"（未知工具 {name}）"
    return str(await tool.ainvoke(args or {}))


async def executor(state: DJState, *, config: RunnableConfig) -> dict:
    """处理 state.messages 最后一条 AIMessage 上的所有 tool_calls。

    对每个 tool_call:
    - destructive  → interrupt() 等用户确认；用户 reject 则塞拒绝信息当结果
    - 普通         → 直接执行

    返回 {"messages": [ToolMessage, ...]}，按 tool_calls 顺序对齐。

    **签名约束**：
    - 必须是 `async`：sync 节点会被 LangGraph 通过 run_in_executor 丢到线程池跑，
      contextvar 不会跨线程传播。
    - 必须接 `config: RunnableConfig` kwarg：Python < 3.11 下 LangGraph 不会自动把
      config 绑到 contextvar（参考 `langgraph.config.get_config` 的 warning），
      要靠 KWARGS_CONFIG_KEYS 注入后我们手动 set；这样 `interrupt()` 才能取到 config。
      Python ≥ 3.11 也无害（只是双重保险）。
    """
    # 把 config 写进 contextvar，让 interrupt() 内部的 get_config() 能读到
    needs_manual_bind = sys.version_info < (3, 11)
    token = var_child_runnable_config.set(config) if needs_manual_bind else None
    try:
        return await _run_executor(state)
    finally:
        if token is not None:
            var_child_runnable_config.reset(token)


async def _run_executor(state: DJState) -> dict:
    msgs = state.get("messages") or []
    last: Optional[AIMessage] = None
    for m in reversed(msgs):
        if isinstance(m, AIMessage):
            last = m
            break
    if last is None or not getattr(last, "tool_calls", None):
        return {"messages": []}

    confirmations = {}
    for index, tc in enumerate(last.tool_calls):
        name = _tc_field(tc, "name", "?")
        if name in DESTRUCTIVE_TOOLS:
            args = _tc_field(tc, "args", {}) or {}
            confirmations[index] = interrupt(
                {
                    "type": "tool_confirmation",
                    "tool": name,
                    "args": args,
                    "summary": _summarize(name, args),
                }
            )

    # 拷贝旧 session list（每轮内部追加，return 时整体覆盖回 state）
    session_played = list(state.get("session_played_ids") or [])
    session_recommended = list(state.get("session_recommended_ids") or [])
    quality_reports = list(state.get("quality_reports") or [])
    quality_details: list[tuple[str, dict]] = []

    # 推荐工具从 state 读取会话去重记录，播放工具读取候选来源。
    state_token = set_current_state(state)
    quality_token = set_quality_detail_sink(quality_details)
    try:
        tool_messages: list[ToolMessage] = []
        for index, tc in enumerate(last.tool_calls):
            name = _tc_field(tc, "name", "?")
            args = _tc_field(tc, "args", {}) or {}
            call_id = _tc_field(tc, "id")

            if index in confirmations:
                decision = confirmations[index]
                approved = bool(decision and decision.get("approved"))
                if not approved:
                    reason = (decision or {}).get("reason") or "用户取消"
                    tool_messages.append(
                        ToolMessage(
                            name=name,
                            tool_call_id=call_id,
                            content=f"用户取消了 {name} 操作：{reason}",
                        )
                    )
                    continue

            # play_song / play_track_by_name 通过 _now_playing 前后对比检测新播曲。
            # 工具失败时 set_now_playing 不会被调，after 与 before 同，自动跳过。
            before_meta = get_now_playing() if name in _PLAY_TOOLS else None

            detail_start = len(quality_details)
            status = "success"
            try:
                result_text = await _run_tool(name, args)
            except Exception as error:
                log.exception("tool %s failed", name)
                status = "error"
                result_text = f"工具 {name} 执行失败"
                if is_transient_error(error):
                    result_text += "，上游服务暂时不可用。"
            tool_messages.append(
                ToolMessage(name=name, tool_call_id=call_id, content=result_text, status=status)
            )

            # ---- 中期-A session 去重数据采集 ----
            if name in _RECOMMEND_TOOLS:
                cand_ids = [c["track_id"] for c in parse_candidates(result_text)]
                details = (
                    {"flags": ["tool_execution_error"]}
                    if status == "error"
                    else latest_details(quality_details[detail_start:], name)
                )
                quality_reports.append(
                    build_quality_report(name, result_text, args, details)
                )
                if cand_ids:
                    session_recommended = _append_capped(
                        session_recommended, cand_ids, _SESSION_CAP
                    )
            elif name in _PLAY_TOOLS and status == "success":
                after_meta = get_now_playing()
                if (
                    after_meta is not None
                    and after_meta.track_id
                    and (before_meta is None or after_meta.track_id != before_meta.track_id)
                ):
                    session_played = _append_capped(
                        session_played, [after_meta.track_id], _SESSION_CAP
                    )

        return {
            "messages": tool_messages,
            "session_played_ids": session_played,
            "session_recommended_ids": session_recommended,
            "quality_reports": quality_reports,
        }
    finally:
        reset_quality_detail_sink(quality_token)
        reset_current_state(state_token)
