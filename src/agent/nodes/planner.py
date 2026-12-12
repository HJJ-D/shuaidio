"""Planner 节点 — 决定调哪些工具。

设计要点：
- 系统提示不是 DJ 人格，而是技术指令（"你是执行规划层，只负责调工具"）。
  最终面向用户的文字由 responder 节点用 DJ 人格 prompt 生成。
- 把 enriched_context（时间/最近播放/反馈）通过系统提示注入，让 planner 能感知。
- 没有 tool_calls 的 AIMessage = 工具调用循环结束，路由到 responder。
"""

from __future__ import annotations

import uuid
from typing import Callable

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from src.agent.llm import Provider, get_llm, invoke_llm
from src.agent.message_context import current_turn
from src.agent.state import DJState
from src.agent.tools import DISCOVER_TOOLS, LIBRARY_TOOLS
from src.agent.track_reference import resolve_track

PLANNER_BASE_PROMPT = """你是 MoodDJ 的执行规划层，不直接回复用户，只选择工具。

# 通用规则
- intent_router 已完成语义分类、指代消解和槽位清洗；优先服从 request_kind，槽位直接
  用作工具参数，不要从原文重新猜名字。
- 一轮内每个检索/推荐工具最多调用一次；已有合适 candidates 时不要重复检索。
- 按名字搜索必须走 Spotify 工具。search_by_vibe 只接受英文音频语义描述，绝不能包含
  艺人名、歌名或中文人名。
- play_track_by_name / list_by_artist 调完即结束本轮，不要紧接着调用其他工具。
- 不确定时少调工具，让 responder 反问；不要为了必须调用而乱选工具。
- 收集到足够结果后返回无 tool_calls 的消息，由 responder 接管。
"""

_REQUEST_RULES: dict[str, str] = {
    "exact_track": """# 当前请求：播放指定歌曲
调用 play_track_by_name。query 使用已清洗的“artist - track”；没有 artist 时只传 track。""",
    "artist_catalog": """# 当前请求：播放某艺人的歌
调用 list_by_artist(artist=已清洗 artist)：library 模式传 scope="liked_only"，discover 模式
传 scope="outside_liked"。有已解析的 vibe 时传入 vibe。返回该艺人的候选队列。""",
    "similar_to_reference": """# 当前请求：基于艺人/歌曲寻找相似内容
- discover 模式：调用 recommend_like(reference=artist/track 组成的干净参照或用户参照原话，
  有已解析的 vibe 时一并传入)。
- library 模式不提供 recommend_like：调用 list_by_artist(scope="liked_only")，给收藏中
  该艺人本人的曲目。
不要把参照艺人或歌曲塞进 search_by_vibe。""",
    "vibe": """# 当前请求：按情绪/场景/曲风推荐
- library 模式：调用 search_by_vibe，把已解析 vibe 翻译/扩写成英文音乐描述。
- discover 模式：调用 discover_by_vibe(vibe=已解析 vibe)，中文可直接使用。""",
    "open_recommendation": """# 当前请求：无参照的开放推荐
- discover 模式：调用 recommend_for_me，vibe 可空；不要编造参照。
- library 模式：调用 pick_random_from_library。""",
    "playback_control": """# 当前请求：播放控制
暂停/停止用 pause；下一首/切歌用 skip；继续/恢复用不带 track_id 的 play_song。""",
    "candidate_playback": """# 当前请求：播放上文候选
从最近 ToolMessage 找到用户指代项的 id，调用 play_song(track_id=id)。若上文没有可解析 id，
不要猜 track_id，让 responder 反问。""",
    "negative_feedback": """# 当前请求：负反馈
调用 dislike_recommendation(track_id?, reason?)。这是本地排除，不是 Spotify 删除；未明确
指代时 track_id 可省略，由工具取最近 top-1。""",
    "library_remove": """# 当前请求：从 Spotify 收藏删除
调用 remove_from_library(track_id=上文真实出现的 id)。这是 destructive 操作，executor 会
负责 HITL；找不到 id 时不要猜，让 responder 反问。""",
    "now_playing_query": """# 当前请求：询问或引用当前在播
当前上下文已有在播信息时直接使用，不必调工具；没有信息时调用 now_playing。若用户要求
相似新歌，取得歌曲/艺人后再调用 recommend_like。""",
    "unknown": """# 当前请求：无法可靠判断
不要调用工具，返回无 tool_calls 的内部消息，让 responder 向用户澄清。""",
}

_LEGACY_NAMED_RULES = """# 当前请求：按名字播放或寻找相似内容（兼容旧状态）
- 有 track：play_track_by_name(query=artist - track 或 track)。
- 只有 artist 且用户明确要相似/别的/新歌：discover 模式用 recommend_like，
  library 模式用 list_by_artist。
- 只有 artist 且想听本人：list_by_artist。任何名字都不能传给 search_by_vibe。"""

_REFLECTION_RULES = """# Reflector 重试规则（优先级高于当前请求规则）
反思提示非空代表上次结果不够好，必须按提示重新调用工具，不能直接停止。
- revised_query 已是英文，优先直接用于 search_by_vibe。
- note 要求改用 list_by_artist 时，用已解析 artist 调用它，不再调用按名播放工具。
- note 指出不是 vibe 请求时，停止 search_by_vibe，改用提示指定的按名/相似推荐工具。
"""

# Router 分类后的工具硬边界。Prompt 负责引导，白名单负责阻止明显错误的调用真正执行。
_ALLOWED_TOOLS_BY_KIND: dict[str, set[str]] = {
    "exact_track": {"play_track_by_name"},
    "artist_catalog": {"list_by_artist"},
    "similar_to_reference": {"recommend_like", "list_by_artist"},
    "vibe": {"search_by_vibe", "discover_by_vibe"},
    "open_recommendation": {"recommend_for_me", "pick_random_from_library"},
    "playback_control": {"pause", "skip", "play_song"},
    "candidate_playback": {"play_song"},
    "negative_feedback": {"dislike_recommendation"},
    "library_remove": {"remove_from_library"},
    "now_playing_query": {"now_playing", "recommend_like"},
    # 旧 checkpoint 仍让 Planner 按原文在这三者中判断。
    "legacy_named": {"play_track_by_name", "list_by_artist", "recommend_like"},
}

_TRACK_ACTIONS = {
    "candidate_playback": "play_song",
    "negative_feedback": "dislike_recommendation",
    "library_remove": "remove_from_library",
}


def _call_message(name: str, args: dict) -> AIMessage:
    return AIMessage(content="", tool_calls=[{
        "name": name,
        "args": args,
        "id": "call_" + uuid.uuid4().hex[:8],
        "type": "tool_call",
    }])


def _format_context(state: DJState) -> str:
    """planner 看到的上下文：当前时段 / 时间 / 意图 / 已解析槽位 / 会话画像。

    **不**注入 recent_summary（7 天长期画像）—— Q4 决策：planner 不看长期记忆，
    避免长期画像淹没"当下场景请求"的优先级。但**会**注入 session_context
    （本次会话进行中的累积，docs/conversation_context.md §2.D）—— 那是"当下"的一部分。
    """
    from src.agent.session_context import format_session_context
    from src.services.memory import format_long_term_for_prompt

    ctx = state.get("enriched_context") or {}
    parts = []
    if "day_phase" in ctx:
        parts.append(f"- 当前时段：{ctx['day_phase']}（{ctx.get('hour', '?')} 点）")
    if "now_iso" in ctx:
        parts.append(f"- 现在时间：{ctx['now_iso']}")
    if state.get("intent"):
        parts.append(f"- 已识别意图：{state['intent']}")
    request_kind = state.get("request_kind") or (state.get("pending_request") or {}).get(
        "request_kind"
    )
    if request_kind:
        parts.append(f"- 细分请求类型：{request_kind}")

    # 当前在播（用户问"这首是什么"或要"类似这首的歌"时，直接据此决策，无需再调 now_playing）
    np = ctx.get("now_playing")
    if np:
        from src.agent.now_playing import format_for_prompt as fmt_now_playing

        np_line = fmt_now_playing(np)
        if np_line:
            parts.append(f"- {np_line}")

    # 已解析槽位（router 已清洗，planner 直接当工具参数用）
    pending = state.get("pending_request") or {}
    slot_parts = [
        f"{k}={pending[k]}"
        for k in ("artist", "track", "vibe")
        if pending.get(k)
    ]
    if slot_parts:
        parts.append("- 已解析槽位（已清洗，直接用作工具参数）：" + ", ".join(slot_parts))

    sc = format_session_context(state.get("session_context"))
    if sc:
        parts.append(f"- 本次会话进行中：{sc}")

    long_term = format_long_term_for_prompt(state.get("long_term_memories") or [])
    if long_term:
        parts.append(long_term)
    from src.agent.nodes.long_term_memory import format_file_memory

    if memory := format_file_memory(state):
        parts.append(memory)

    return "\n".join(parts) if parts else "(无额外上下文)"


def _resolve_request_kind(state: DJState) -> str:
    """取 Router 的细分类；兼容升级前没有 request_kind 的 checkpoint/eval 状态。"""
    pending = state.get("pending_request") or {}
    kind = state.get("request_kind") or pending.get("request_kind")
    if kind:
        return str(kind)

    intent = state.get("intent")
    if intent == "play_by_name":
        return "exact_track" if pending.get("track") else "legacy_named"
    if intent == "recommend":
        return "vibe" if pending.get("vibe") else "open_recommendation"
    if intent == "play":
        return "playback_control"
    if intent == "remove":
        return "negative_feedback"
    return "unknown"


def _format_reflection(state: DJState) -> str:
    note = state.get("reflection_note")
    revised = state.get("revised_query")
    attempts = state.get("reflection_count") or 0
    if attempts <= 0 or not (note or revised):
        return ""
    lines = [f"# 反思提示（第 {attempts} 次重试）"]
    if note:
        lines.append(f"- note: {note}")
    if revised:
        lines.append(f"- revised_query (建议直接使用): {revised}")
    return "\n".join(lines)


def _build_system_prompt(state: DJState) -> str:
    """按请求类型渐进式拼装 Planner 指令，不触发额外 LLM/工具调用。"""
    kind = _resolve_request_kind(state)
    request_rules = (
        _LEGACY_NAMED_RULES
        if kind == "legacy_named"
        else _REQUEST_RULES.get(kind, _REQUEST_RULES["unknown"])
    )
    source = "library" if state.get("recommend_source") == "library" else "discover"
    sections = [
        PLANNER_BASE_PROMPT,
        f"# 当前推荐来源\n{source}（可调用工具已按该模式物理隔离）",
        request_rules,
        f"# 当前上下文\n{_format_context(state)}",
    ]
    reflection = _format_reflection(state)
    if reflection:
        sections.extend((_REFLECTION_RULES, reflection))
    return "\n\n".join(section.strip() for section in sections if section.strip())


def _tool_name(tool_call) -> str:  # noqa: ANN001 - provider 可能返回 dict 或对象
    if isinstance(tool_call, dict):
        return str(tool_call.get("name") or "")
    return str(getattr(tool_call, "name", "") or "")


def _tool_calls_allowed(state: DJState, response: AIMessage) -> bool:
    """确定性校验 Planner 输出是否符合 Router 分类；无调用视为合法停止。"""
    calls = getattr(response, "tool_calls", None) or []
    if not calls:
        return True
    kind = _resolve_request_kind(state)
    allowed = _ALLOWED_TOOLS_BY_KIND.get(kind)
    return allowed is not None and all(_tool_name(call) in allowed for call in calls)


def _route_errors(state: DJState) -> list[str]:
    """校验 Router 的 request_kind 与必要槽位是否自洽。"""
    kind = _resolve_request_kind(state)
    pending = state.get("pending_request") or {}
    errors: list[str] = []
    if kind == "exact_track" and not pending.get("track"):
        errors.append("exact_track 缺少 track")
    elif kind == "artist_catalog" and not pending.get("artist"):
        errors.append("artist_catalog 缺少 artist")
    elif kind == "similar_to_reference" and not (
        pending.get("artist") or pending.get("track")
    ):
        errors.append("similar_to_reference 缺少 artist/track 参照")
    elif kind == "vibe" and not pending.get("vibe"):
        errors.append("vibe 请求缺少 vibe")
    return errors


def make_planner(
    provider: Provider | None = None,
    model: str | None = None,
) -> Callable[[DJState], dict]:
    llm = get_llm(provider=provider, model=model, temperature=0.3, managed_retries=True)
    # 按推荐来源模式预绑定两套工具集（物理隔离，详见 docs/recommend_source_toggle.md §3.5）。
    # 构造时各绑一次，planner 调用时按 state.recommend_source 选用 —— 杜绝路由漂移。
    _llm_discover = llm.bind_tools(DISCOVER_TOOLS)
    _llm_library = llm.bind_tools(LIBRARY_TOOLS)

    def planner(state: DJState) -> dict:
        # ---- 按键强制调工具（绕过 LLM 选工具，详见 docs/external_rec_cf.md §A）----
        # 前端"深度推荐"按钮 / 地图种子篮子触发：直接构造 deep_discover 的 tool_call。
        # 物理确定，不依赖 planner LLM 的判断。消费后清空 forced_tool 防循环重触发。
        forced = state.get("forced_tool")
        if forced == "deep_discover":
            args = {
                "vibe": state.get("forced_vibe") or None,
                "seed_track_ids": state.get("seed_track_ids") or None,
                "top_k": 8,
            }
            return {"messages": [_call_message("deep_discover", args)], "forced_tool": None}

        turn = current_turn(state.get("messages") or [])
        user = turn[0] if turn and isinstance(turn[0], HumanMessage) else None
        track_tool = _TRACK_ACTIONS.get(_resolve_request_kind(state))
        if track_tool:
            text = user.text if user is not None else ""
            track_id = resolve_track(state, text)
            if not track_id:
                return {"track_clarification": "你指哪一首？告诉我曲名，或者它在当前队列里的序号。"}
            args = {"track_id": track_id}
            if track_tool == "dislike_recommendation":
                args["reason"] = text
            return {"messages": [_call_message(track_tool, args)]}

        pending = state.get("pending_request") or {}
        artist, vibe = pending.get("artist"), pending.get("vibe")
        if _resolve_request_kind(state) == "artist_catalog" and artist and vibe:
            scope = "liked_only" if state.get("recommend_source") == "library" else "outside_liked"
            return {"messages": [_call_message("list_by_artist", {
                "artist": artist, "vibe": vibe, "scope": scope,
            })]}

        route_errors = _route_errors(state)
        if route_errors:
            return {
                "messages": [
                    AIMessage(content="路由结果不完整：" + "；".join(route_errors), name="planner")
                ],
                "reflection_note": "；".join(route_errors),
            }

        # Reflector 已经给出具体工具和参数时，仍经过 Planner 节点，但无需再请求一次 LLM。
        retry = state.get("reflection_retry")
        if retry:
            target = str(retry.get("tool") or "")
            available = (
                LIBRARY_TOOLS
                if state.get("recommend_source") == "library"
                else DISCOVER_TOOLS
            )
            available_names = {tool.name for tool in available}
            allowed_for_kind = _ALLOWED_TOOLS_BY_KIND.get(
                _resolve_request_kind(state), set()
            )
            if target in available_names and target in allowed_for_kind:
                ai = _call_message(target, dict(retry.get("args") or {}))
                return {
                    "messages": [ai],
                    "reflection_retry": None,
                    "revised_query": None,
                }
            return {
                "messages": [
                    AIMessage(content="反思重试工具不符合当前请求或推荐模式", name="planner")
                ],
                "reflection_retry": None,
                "revised_query": None,
            }

        llm_with_tools = (
            _llm_library if state.get("recommend_source") == "library" else _llm_discover
        )
        system = SystemMessage(content=_build_system_prompt(state))
        messages = [system, user] if user is not None else [system]
        response = invoke_llm(llm_with_tools, messages, operation="planner")
        if not _tool_calls_allowed(state, response):
            response = AIMessage(content="规划结果违反 request_kind 工具边界，停止执行并澄清")
        if not response.tool_calls:
            response = response.model_copy(update={"name": "planner"})
        # 重置 revised_query（已被消费），保留 reflection_count 给后续判断
        return {"messages": [response], "revised_query": None}

    return planner
