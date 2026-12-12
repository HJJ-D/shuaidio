"""Responder 节点 — 用候选模板或 DJ 人格模型生成最终回复。

跟 planner 的区别：
- 不 bind tools（不会再触发工具调用）
- 使用完整的 DJ 人格 system prompt
- 可以用和 planner 不同的模型（比如 Claude 写文案 + Gemini 做规划）
- **异步 + astream**：让 LangGraph 的 astream_events 能在前端逐 token 推送

接收到的 state.messages 里已经有：
- 用户原始消息
- planner 产生的若干 AIMessage（可能含 tool_calls）
- ToolMessage（候选歌列表 text）
"""

from __future__ import annotations

from typing import Awaitable, Callable

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from src.agent.candidates import (
    matching_published_queue,
    parse_candidates,
    queue_provenance,
    visible_tracks,
)
from src.agent.llm import Provider, get_llm, stream_llm
from src.agent.message_context import current_turn, latest_tool_batch, recent_dialogue
from src.agent.prompts import DJ_SYSTEM_PROMPT
from src.agent.state import DJState


def _render_template(state: DJState) -> str | None:
    """仅渲染通过质量检查、与预选模板匹配的本轮候选。"""
    template = state.get("response_template")
    if not template or template != state.get("request_kind"):
        return None
    if state.get("reflection_action") != "ok":
        return None

    messages = current_turn(state.get("messages") or [])
    if len(messages) < 2 or not isinstance(messages[-1], ToolMessage):
        return None
    call_message, result = messages[-2:]
    if not isinstance(call_message, AIMessage) or len(call_message.tool_calls) != 1:
        return None
    call = call_message.tool_calls[0]
    tool = call["name"]
    if result.name != tool or result.tool_call_id != call.get("id"):
        return None

    reports = state.get("quality_reports") or []
    candidates = state.get("candidates") or []
    if not reports or not candidates or not isinstance(result.content, str):
        return None
    report = reports[-1]
    if (
        report["tool"] != tool
        or report["status"] != "pass"
        or report["candidate_count"] != len(candidates)
        # 工具附带说明时，交给 LLM 一并理解候选和说明。
        or sum(bool(line.strip()) for line in result.content.splitlines()) != len(candidates)
    ):
        return None

    tracks = "、".join(f"「{row['artist']} — {row['name']}」" for row in candidates[:3])
    pending = state.get("pending_request") or {}
    library = state.get("recommend_source") == "library"
    if template == "vibe" and tool == ("search_by_vibe" if library else "discover_by_vibe"):
        vibe = pending.get("vibe")
        if vibe:
            return f"按你说的「{vibe}」挑了一组，先听听{tracks}。"
    if template == "artist_catalog" and tool == "list_by_artist":
        args = call["args"]
        artist = pending.get("artist")
        scope = "liked_only" if library else "outside_liked"
        if artist and args.get("artist") == artist and args.get("scope") == scope:
            return f"这位的歌，可以从{tracks}听起。"
    if template == "similar_to_reference" and not library and tool == "recommend_like":
        reference = " - ".join(
            value for value in (pending.get("artist"), pending.get("track")) if value
        )
        if reference and call["args"].get("reference") == reference:
            return f"沿着你给的参照找了一组，先听听{tracks}。"
    return None


async def _build_system_message(state: DJState) -> SystemMessage:
    """DJ_SYSTEM_PROMPT + "当前在播"块 + 可选的"最近 7 天画像"块 + "本次会话进行中"块。

    - 当前在播（now_playing）：闲聊复用本轮快照，工具路径重新读取 Spotify 状态。
    - 7 天画像（recent_summary）：长期记忆，由 context_enricher 现查放在 enriched_context。
    - 本次会话（session_context）：中期记忆，本次会话累积的 artist/vibe，让 DJ "记得"
      刚才聊过什么（docs/conversation_context.md §2.D）。
    各信号样本不足 / 没在播时自然降级为不注入。
    """
    from src.agent.now_playing import fetch_now_playing
    from src.agent.now_playing import format_for_prompt as fmt_now_playing
    from src.agent.session_context import format_session_context
    from src.services.memory import format_for_prompt, format_long_term_for_prompt

    ctx = state.get("enriched_context") or {}
    blocks = [DJ_SYSTEM_PROMPT]

    now_playing = (
        ctx["now_playing"]
        if state.get("intent") == "chat" and "now_playing" in ctx
        else await fetch_now_playing()
    )
    np_line = fmt_now_playing(now_playing)
    if np_line:
        blocks.append(
            "# 当前在播\n"
            f"{np_line}\n"
            "这是用户此刻真实在听的歌。自然地把它纳入你的回应——用户问起就答，"
            "没问也可顺势承接（别生硬复述这一行）。"
        )

    summary_block = format_for_prompt(ctx.get("recent_summary"))
    if summary_block:
        blocks.append(summary_block)

    long_term_block = format_long_term_for_prompt(state.get("long_term_memories") or [])
    if long_term_block:
        blocks.append(long_term_block)
    from src.agent.nodes.long_term_memory import format_file_memory

    if memory := format_file_memory(state):
        blocks.append(memory)

    sc = format_session_context(state.get("session_context"))
    if sc:
        blocks.append(
            "# 本次会话进行中\n"
            f"刚才这会儿你们聊到：{sc}。\n"
            "当成你记得的对话氛围，**别复述**，自然承接即可。"
        )

    if state.get("request_kind") in {"chat", "now_playing_query"}:
        queue = visible_tracks(state)
        if queue:
            rows = "\n".join(
                f"{i}. {row['artist'][:100]} — {row['name'][:100]}"
                for i, row in enumerate(queue[:15], 1)
            )
            published = matching_published_queue(state)
            provenance = None
            if published:
                _, provenance = queue_provenance(published["tool"], published["args"])
            details = f"\n检索依据：{provenance}" if provenance else ""
            blocks.append(f"# 已有队列（用户问起这批歌时参考）\n{rows}{details}")

    if state.get("reflection_action") == "cap" and state.get("candidates"):
        blocks.append("本轮候选未通过检查，未更新播放队列。请说明结果局限或向用户确认方向。")

    # 深度推荐（按钮触发）：用户已用按钮表达意图，别再反问，直接自信地把歌端上来。
    if _last_was_deep_discover(state):
        blocks.append(
            "# 深度推荐已就绪\n"
            "用户按了「深度推荐」按钮（不是普通闲聊），下面候选是为他精挑的曲库外新歌。\n"
            "**直接、自信地把歌端上来**——别再反问“想要什么/什么心情”，他已经用按钮表达了。\n"
            "用一两句串起整组，可点出 1-2 首为什么适合"
            "（参考候选列表后的「召回来源」，但别逐字念）。"
        )

    return SystemMessage(content="\n\n".join(blocks))


def _last_was_deep_discover(state: DJState) -> bool:
    batch = latest_tool_batch(current_turn(state.get("messages") or []))
    return any(
        isinstance(message, ToolMessage) and message.name == "deep_discover"
        and bool(parse_candidates(message.text)) for message in batch
    )


def _reply_messages(state: DJState) -> list:
    messages = state.get("messages") or []
    turn = current_turn(messages)
    dialogue = recent_dialogue(messages, limit=2)
    user = turn[:1] if turn and isinstance(turn[0], HumanMessage) else []
    if turn and isinstance(turn[-1], AIMessage) and not turn[-1].tool_calls:
        outcome = [turn[-1]] if turn[-1].text else []
    else:
        outcome = latest_tool_batch(turn)
    return [*dialogue, *user, *outcome]


def make_responder(
    provider: Provider | None = None,
    model: str | None = None,
) -> Callable[[DJState], Awaitable[dict]]:
    """构造 responder 节点。

    Args:
        provider: 可以独立于 planner 选择不同 provider（例如用 Claude 写文案）。
                  None 时跟随全局默认。
    """
    llm = get_llm(provider=provider, model=model, temperature=0.8, managed_retries=True)

    async def responder(state: DJState) -> dict:
        if memory_reply := state.get("memory_reply"):
            return {"messages": [AIMessage(content=memory_reply)]}
        clarification = state.get("track_clarification")
        if clarification:
            return {"messages": [AIMessage(content=clarification)]}
        text = _render_template(state)
        if text is not None:
            return {"messages": [AIMessage(content=text)]}

        system_msg = await _build_system_message(state)
        reply = await stream_llm(llm, [system_msg, *_reply_messages(state)], operation="responder")
        return {"messages": [reply]}

    return responder
