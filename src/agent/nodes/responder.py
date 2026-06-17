"""Responder 节点 — 用 DJ 人格生成最终面向用户的回复。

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

from langchain_core.messages import AIMessage, AIMessageChunk, SystemMessage

from src.agent.llm import Provider, get_llm
from src.agent.prompts import DJ_SYSTEM_PROMPT
from src.agent.state import DJState


async def _build_system_message(state: DJState) -> SystemMessage:
    """DJ_SYSTEM_PROMPT + "当前在播"块 + 可选的"最近 7 天画像"块 + "本次会话进行中"块。

    - 当前在播（now_playing）：现查 Spotify，让 DJ 永远知道用户此刻在听什么歌。
      **聊天路径也经过 responder**，而那条路径绕过了 context_enricher，所以必须在这里
      现查（不能依赖 enriched_context）。
    - 7 天画像（recent_summary）：长期记忆，由 context_enricher 现查放在 enriched_context。
    - 本次会话（session_context）：中期记忆，本次会话累积的 artist/vibe，让 DJ "记得"
      刚才聊过什么（docs/conversation_context.md §2.D）。
    各信号样本不足 / 没在播时自然降级为不注入。
    """
    from src.agent.now_playing import fetch_now_playing, format_for_prompt as fmt_now_playing
    from src.agent.session_context import format_session_context
    from src.services.memory import format_for_prompt

    ctx = state.get("enriched_context") or {}
    blocks = [DJ_SYSTEM_PROMPT]

    np_line = fmt_now_playing(await fetch_now_playing())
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

    sc = format_session_context(state.get("session_context"))
    if sc:
        blocks.append(
            "# 本次会话进行中\n"
            f"刚才这会儿你们聊到：{sc}。\n"
            "当成你记得的对话氛围，**别复述**，自然承接即可。"
        )

    # 深度推荐（按钮触发）：用户已用按钮表达意图，别再反问，直接自信地把歌端上来。
    if _last_was_deep_discover(state):
        blocks.append(
            "# 深度推荐已就绪\n"
            "用户按了「深度推荐」按钮（不是普通闲聊），下面候选是为他精挑的曲库外新歌。\n"
            "**直接、自信地把歌端上来**——别再反问“想要什么/什么心情”，他已经用按钮表达了。\n"
            "用一两句串起整组，可点出 1-2 首为什么适合（参考候选列表后的「召回来源」，但别逐字念）。"
        )

    return SystemMessage(content="\n\n".join(blocks))


def _last_was_deep_discover(state: DJState) -> bool:
    """最近一条产候选的 ToolMessage 是不是 deep_discover（决定是否注入"直接上歌"指令）。"""
    from langchain_core.messages import ToolMessage

    _CANDIDATE_TOOLS = {
        "search_by_vibe", "discover_by_vibe", "deep_discover",
        "pick_random_from_library", "recommend_like", "recommend_for_me",
        "list_by_artist",
    }
    for m in reversed(state.get("messages") or []):
        if isinstance(m, ToolMessage) and getattr(m, "name", None) in _CANDIDATE_TOOLS:
            return m.name == "deep_discover"
    return False


def make_responder(
    provider: Provider | None = None,
    model: str | None = None,
) -> Callable[[DJState], Awaitable[dict]]:
    """构造 responder 节点。

    Args:
        provider: 可以独立于 planner 选择不同 provider（例如用 Claude 写文案）。
                  None 时跟随全局默认。
    """
    llm = get_llm(provider=provider, model=model, temperature=0.8)

    async def responder(state: DJState) -> dict:
        # 用 astream 让 LangGraph 在每个 token 上触发 on_chat_model_stream 事件。
        # 同步 invoke 在 async 上下文里不会触发流式回调，前端就拿不到逐字打字效果。
        system_msg = await _build_system_message(state)
        agg: AIMessageChunk | None = None
        async for chunk in llm.astream([system_msg, *state["messages"]]):
            agg = chunk if agg is None else agg + chunk

        if agg is None:
            # 极端情况：模型一个 chunk 都没吐
            return {"messages": [AIMessage(content="")]}
        return {"messages": [agg]}

    return responder
