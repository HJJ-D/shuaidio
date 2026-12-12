"""Reflector 节点 — 候选质量自检 + 必要时给 planner 提修订建议。

放在 executor 之后、responder 之前。

判定逻辑（按优先级）：
1. 上一条 ToolMessage 不在语义质量工具集合 → 直接 ok 放行并透传候选。
   recommend_like 也走 ok（候选不足由 tool 文本附说明，不自动重跑昂贵流水线）。
2. 已达最大重试次数 → cap 收尾。
3. request_kind 由 intent_router 提供，Reflector 不再用 LLM 重做意图分类。
4. 只有 vibe 类质量工具会调用 LLM judge：
   - search_by_vibe：库内检索，最多重试 2 次
   - discover_by_vibe：库外发现流水线较贵，最多重试 1 次
5. LLM 只判断候选是否贴合已解析 vibe；不贴合时给 revised_query，并输出结构化
   reflection_retry，Planner 直接执行该动作。

输出:
    {
      "reflection_count": int,
      "revised_query": str | None,
      "reflection_note": str,
      "reflection_action": "ok" | "retry" | "cap",
      "candidates": list[dict],     # 解析后的，给 SSE / responder 后续用
    }

下游路由（在 graph.py 的条件边里）:
    action="retry" → planner（优先消费 reflection_retry 直接构造工具调用）
    action="ok" / "cap" → responder
"""

from __future__ import annotations

from typing import Callable

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from pydantic import BaseModel, Field

from src.agent.candidates import parse_candidates
from src.agent.llm import Provider, get_llm, get_structured_llm, invoke_llm
from src.agent.message_context import current_turn
from src.agent.state import DJState

MAX_REFLECTIONS = 2

REFLECTOR_SYSTEM_PROMPT = """你是 MoodDJ 推荐流水线的质量自检器。

输入：
- intent_router 已解析好的 vibe（中文 / 英文都可能）
- 上一次工具实际使用的 query / vibe
- 工具返回的 top-K 候选（artist — title + 相似度 score）；可能为空

任务：
1. 判断 quality_ok：候选是否贴合用户的 vibe 需求。注意 score 已做 cosine，
   0.30 以上算贴合，0.20-0.30 算勉强，0.20 以下基本不沾边。
   候选为空（0 候选）= 不贴合。

2. 如果 quality_ok=False，给一个**新的英文 query**：
   - 用更具体的英文音乐描述词（mood + instrument + tempo + scene）
   - 不要和上一次 query 完全相同
   - 别加任何中文

reason 限 25 字内中文。"""


class ReflectionDecision(BaseModel):
    quality_ok: bool = Field(
        description="候选是否贴合已解析的 vibe、可以交给 responder 收尾。"
    )
    reason: str = Field(description="一句话理由，<=25 个中文字符", max_length=80)
    revised_query: str | None = Field(
        default=None,
        description=(
            "仅当 quality_ok=False 时填，英文音乐描述；其它情况留 null。"
        ),
    )


_QUALITY_TOOLS = {"search_by_vibe", "discover_by_vibe"}
_MAX_RETRIES_BY_TOOL = {"search_by_vibe": 2, "discover_by_vibe": 1}

# 按名找歌的工具：它们的 REFERENCE_NOT_FOUND 触发"换路重试"兜底（Bug A）。
# 复用 reflection_count 当统一重试上限，不另设计数器（docs/conversation_context.md §2.C）。
_NAME_TOOLS = {"play_track_by_name", "list_by_artist"}


def _last_tool_output(state: DJState) -> tuple[str, str, dict]:
    """返回最后一个 ToolMessage 及产生它的工具参数。"""
    msgs = current_turn(state.get("messages") or [])
    last_tool_msg: ToolMessage | None = None
    for msg in reversed(msgs):
        if isinstance(msg, ToolMessage):
            last_tool_msg = msg
            break
    if last_tool_msg is None:
        return "", "", {}

    tool_name = getattr(last_tool_msg, "name", None) or ""
    raw = str(last_tool_msg.content)
    args: dict = {}
    target_call_id = getattr(last_tool_msg, "tool_call_id", None)
    for msg in reversed(msgs):
        tool_calls = getattr(msg, "tool_calls", None)
        if not tool_calls:
            continue
        for tc in tool_calls:
            name = tc.get("name") if isinstance(tc, dict) else getattr(tc, "name", "")
            tc_id = tc.get("id") if isinstance(tc, dict) else getattr(tc, "id", None)
            if name != tool_name:
                continue
            if target_call_id and tc_id and tc_id != target_call_id:
                continue
            args = (
                tc.get("args") if isinstance(tc, dict) else getattr(tc, "args", {})
            ) or {}
            break
        if args:
            break
    return tool_name, raw, args


def _last_user_text(state: DJState) -> str:
    for msg in reversed(state.get("messages", [])):
        if isinstance(msg, HumanMessage):
            return str(msg.content)
    return ""


def _request_kind(state: DJState) -> str:
    pending = state.get("pending_request") or {}
    return str(state.get("request_kind") or pending.get("request_kind") or "unknown")


def _latest_quality_report(state: DJState, tool_name: str) -> dict:
    for report in reversed(state.get("quality_reports") or []):
        if report.get("tool") == tool_name:
            return report
    return {}


def _named_retry(state: DJState) -> dict | None:
    """把误入 vibe 工具的按名请求转换为确定性修正动作。"""
    pending = state.get("pending_request") or {}
    kind = _request_kind(state)
    artist = (pending.get("artist") or "").strip()
    track = (pending.get("track") or "").strip()
    artist_scope = (
        "liked_only" if state.get("recommend_source") == "library" else "outside_liked"
    )
    if kind == "exact_track" and track:
        query = " - ".join(part for part in (artist, track) if part)
        return {"tool": "play_track_by_name", "args": {"query": query}, "reason": "按名播放"}
    if kind == "artist_catalog" and artist:
        return {
            "tool": "list_by_artist",
            "args": {"artist": artist, "scope": artist_scope},
            "reason": "按艺人列歌",
        }
    if kind == "similar_to_reference" and (artist or track):
        if state.get("recommend_source") == "library":
            if artist:
                return {
                    "tool": "list_by_artist",
                    "args": {"artist": artist, "scope": "liked_only"},
                    "reason": "库内按艺人列歌",
                }
            return None
        reference = " - ".join(part for part in (artist, track) if part)
        return {"tool": "recommend_like", "args": {"reference": reference}, "reason": "按参照推荐"}
    return None


def make_reflector(
    provider: Provider | None = None,
    model: str | None = None,
) -> Callable[[DJState], dict]:
    """构造 reflector 节点（柯里化 — 闭包绑 LLM）。"""
    llm = get_llm(provider=provider, model=model, temperature=0.0, managed_retries=True)
    judge = get_structured_llm(llm, ReflectionDecision, provider)

    def reflect(state: DJState, tool_name: str, raw: str, tool_args: dict) -> dict:
        messages = state.get("messages") or []
        if messages and isinstance(messages[-1], ToolMessage) and messages[-1].status == "error":
            return {
                "candidates": [],
                "reflection_note": "工具执行失败，交由 DJ 说明",
                "revised_query": None,
                "reflection_action": "cap",
                "reflection_retry": None,
            }
        attempts = int(state.get("reflection_count") or 0)
        request_kind = _request_kind(state)
        candidates = parse_candidates(raw) if raw else []
        quality = _latest_quality_report(state, tool_name)

        if not raw:
            return {
                "candidates": state.get("candidates") or [],
                "reflection_note": "no tool output",
                "revised_query": None,
                "reflection_action": "ok",
                "reflection_retry": None,
            }

        # 按名失败时保持 request_kind 原意。精确歌曲找不到不能退化成艺人歌单。
        if tool_name in _NAME_TOOLS and raw.startswith("REFERENCE_NOT_FOUND"):
            pending = state.get("pending_request") or {}
            artist = (pending.get("artist") or "").strip()
            should_retry_artist = (
                request_kind in {"artist_catalog", "unknown"}
                and tool_name != "list_by_artist"
                and bool(artist)
                and attempts < MAX_REFLECTIONS
            )
            if should_retry_artist:
                scope = (
                    "liked_only"
                    if state.get("recommend_source") == "library"
                    else "outside_liked"
                )
                return {
                    "candidates": [],
                    "reflection_count": attempts + 1,
                    "reflection_note": f"按艺人「{artist}」改用 list_by_artist",
                    "revised_query": None,
                    "reflection_action": "retry",
                    "reflection_retry": {
                        "tool": "list_by_artist",
                        "args": {"artist": artist, "scope": scope},
                        "reason": "艺人请求改用艺人列表",
                    },
                }
            return {
                "candidates": [],
                "reflection_count": attempts,
                "reflection_note": "按名请求未命中，保持原意并转 responder 反问",
                "revised_query": None,
                "reflection_action": "ok",
                "reflection_retry": None,
            }

        # recommend_like 有独立的真实性/过滤流水线，当前策略是不自动重复昂贵生成。
        if tool_name == "recommend_like":
            flags = ", ".join(quality.get("flags") or [])
            note = "新歌推荐已就绪" if candidates else "无候选（reference 未解析或全部失败）"
            if flags:
                note += f"；质量标记: {flags}"
            return {
                "candidates": candidates,
                "reflection_count": attempts,
                "reflection_note": note,
                "revised_query": None,
                "reflection_action": "ok",
                "reflection_retry": None,
            }

        # 非 vibe 质量工具只做结果透传，不用 LLM 评判确定性操作或随机推荐。
        if tool_name not in _QUALITY_TOOLS:
            status = quality.get("status") or "not_applicable"
            flags = ", ".join(quality.get("flags") or [])
            return {
                "candidates": candidates,
                "reflection_count": attempts,
                "reflection_note": (
                    f"{tool_name} 确定性质量={status}"
                    + (f"；{flags}" if flags else "")
                ),
                "revised_query": None,
                "reflection_action": "ok",
                "reflection_retry": None,
            }

        # vibe 工具与 Router 分类冲突属于规划错误，用结构化状态纠正，不再让 LLM 分类。
        if request_kind != "vibe":
            correction = _named_retry(state)
            if correction and attempts < MAX_REFLECTIONS:
                return {
                    "candidates": [],
                    "reflection_count": attempts + 1,
                    "reflection_note": "vibe 工具违反 request_kind，按结构化路由纠正",
                    "revised_query": None,
                    "reflection_action": "retry",
                    "reflection_retry": correction,
                }
            return {
                "candidates": candidates,
                "reflection_count": attempts,
                "reflection_note": "vibe 工具违反 request_kind，无法安全自动纠正",
                "revised_query": None,
                "reflection_action": "cap",
                "reflection_retry": None,
            }

        hard_constraints = quality.get("hard_constraints") or {}
        hard_failures = [name for name, passed in hard_constraints.items() if not passed]
        if hard_failures:
            return {
                "candidates": candidates,
                "reflection_count": attempts,
                "reflection_note": "硬约束失败: " + ", ".join(hard_failures),
                "revised_query": None,
                "reflection_action": "cap",
                "reflection_retry": None,
            }

        max_retries = _MAX_RETRIES_BY_TOOL[tool_name]
        if attempts >= max_retries:
            return {
                "candidates": candidates,
                "reflection_count": attempts,
                "reflection_note": f"{tool_name} 已重试 {attempts} 次，停止反思",
                "revised_query": None,
                "reflection_action": "cap",
                "reflection_retry": None,
            }

        pending = state.get("pending_request") or {}
        resolved_vibe = str(pending.get("vibe") or _last_user_text(state)).strip()
        arg_name = "query" if tool_name == "search_by_vibe" else "vibe"
        previous_query = str(tool_args.get(arg_name) or "").strip()
        if candidates:
            top_sim = max(c["similarity"] for c in candidates)
            candidates_preview = "\n".join(
                f"- [{c['similarity']:.3f}] {c['artist']} — {c['name']}"
                for c in candidates[:8]
            )
        else:
            top_sim = 0.0
            candidates_preview = "(0 候选)"

        judge_input = (
            f"# 已解析 vibe\n{resolved_vibe or '(未知)'}\n\n"
            f"# 上一次工具及实际参数\n{tool_name}: {previous_query or '(未知)'}\n\n"
            f"# 统一质量报告\n{quality or '(无报告，按候选文本判断)'}\n\n"
            f"# 候选 Top-{min(8, len(candidates))}\n{candidates_preview}\n"
        )
        try:
            decision = invoke_llm(judge, [
                SystemMessage(content=REFLECTOR_SYSTEM_PROMPT),
                HumanMessage(content=judge_input),
            ], operation="reflector")
        except Exception as e:
            return {
                "candidates": candidates,
                "reflection_count": attempts,
                "reflection_note": f"reflector LLM 异常，跳过: {type(e).__name__}",
                "revised_query": None,
                "reflection_action": "cap",
                "reflection_retry": None,
            }

        if decision.quality_ok:
            return {
                "candidates": candidates,
                "reflection_count": attempts,
                "reflection_note": decision.reason or "候选可用",
                "revised_query": None,
                "reflection_action": "ok",
                "reflection_retry": None,
            }

        revised = (decision.revised_query or "").strip()
        if not revised or revised.casefold() == previous_query.casefold():
            return {
                "candidates": candidates,
                "reflection_count": attempts,
                "reflection_note": decision.reason or "候选偏弱但没有有效的新查询",
                "revised_query": None,
                "reflection_action": "cap",
                "reflection_retry": None,
            }

        retry_args = dict(tool_args)
        retry_args[arg_name] = revised
        return {
            "candidates": candidates,
            "reflection_count": attempts + 1,
            "reflection_note": (
                decision.reason or f"候选偏弱 (top_sim={top_sim:.2f})，重试"
            ),
            "revised_query": revised,
            "reflection_action": "retry",
            "reflection_retry": {
                "tool": tool_name,
                "args": retry_args,
                "reason": decision.reason or "候选偏弱，改写检索描述",
            },
        }

    def reflector(state: DJState) -> dict:
        tool, raw, args = _last_tool_output(state)
        update = reflect(state, tool, raw, args)
        quality = _latest_quality_report(state, tool)
        if update["reflection_action"] == "ok" and update["candidates"] and (
            quality.get("status") in {"pass", "review"}
        ):
            update["published_queue"] = {
                "tool": tool, "args": args, "candidates": update["candidates"],
            }
            update["published_queue_context_id"] = state.get("archive_context_id")
            if state.get("request_kind") == "now_playing_query" and tool == "recommend_like":
                reference = args.get("reference")
                if reference:
                    update["recommendation_goal"] = {
                        "request": {
                            "intent": "play_by_name",
                            "request_kind": "similar_to_reference",
                            "track": reference,
                            "vibe": args.get("vibe"),
                        },
                        "refinement": None,
                    }
        return update

    return reflector
