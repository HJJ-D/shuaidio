"""Reflector 节点 — 候选质量自检 + 必要时给 planner 提修订建议。

放在 executor 之后、responder 之前。

判定逻辑（按优先级）：
1. 上一条 ToolMessage 不在可反思集合（_REFLECTABLE_TOOLS）→ 直接 ok 放行。
   recommend_like 也走 ok（决策 1：候选不足由 tool 文本附说明，不重试）。
2. 已达最大重试次数 → cap 收尾。
3. **总是** 调一次 LLM judge（不再走"0 候选 / 低相似度 → 直接 retry"的快速通道
   ——避免错把非 vibe 类需求当 vibe 类反复 CLAP 重试，浪费 token 且必然失败）。
4. LLM judge 输出 request_is_vibe_based / quality_ok / revised_query 三个信号：
   - request_is_vibe_based=False（用户点的是具体歌/艺人）→ cap，note 提示
     "用户需求不是 vibe 类"，让 responder 用 DJ 语气回应（同时 planner 下次
      路由时会优先 play_track_by_name）
   - vibe 类 + quality_ok → ok
   - vibe 类 + 不 ok + retries < max → retry，带 revised_query

输出:
    {
      "reflection_count": int,
      "revised_query": str | None,
      "reflection_note": str,
      "reflection_action": "ok" | "retry" | "cap",
      "candidates": list[dict],     # 解析后的，给 SSE / responder 后续用
    }

下游路由（在 graph.py 的条件边里）:
    action="retry" → planner（带 revised_query 重跑）
    action="ok" / "cap" → responder
"""

from __future__ import annotations

from typing import Callable

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from pydantic import BaseModel, Field

from src.agent.candidates import parse_candidates
from src.agent.llm import Provider, get_llm
from src.agent.state import DJState

MAX_REFLECTIONS = 2

REFLECTOR_SYSTEM_PROMPT = """你是 MoodDJ 推荐流水线的质量自检器。

输入：
- 用户最新一句话（中文 / 英文都可能）
- 上一次 search_by_vibe 的英文 query
- 工具返回的 top-K 候选（artist — title + 相似度 score）；可能为空

任务（按顺序判断）：

1. 先判断 `request_is_vibe_based`：用户的最新需求是否真的属于情绪 / 场景 /
   曲风 / 抽象画面类（适合 CLAP 跨模态语义检索）？
   - **不是**的情况（重点）：用户点名了具体歌名 / 艺人名 / 中文人名
     （例："放周杰伦的晴天"、"想听陈奕迅"、"听 Bon Iver"）。这些 CLAP 检索
     本来就处理不了，候选不贴合是必然，**不要让 planner 反复重试**。
     设 request_is_vibe_based=False，quality_ok=True（用 cap 收尾），
     reason 写"用户点的是具体歌/艺人，应改用 play_track_by_name"。
   - **是**的情况：继续往下判 quality_ok。

2. 判断 quality_ok：候选是否贴合用户的 vibe 需求。注意 score 已做 cosine，
   0.30 以上算贴合，0.20-0.30 算勉强，0.20 以下基本不沾边。
   候选为空（0 候选）= 不贴合。

3. 如果 quality_ok=False 且 request_is_vibe_based=True，给一个**新的英文 query**：
   - 用更具体的英文音乐描述词（mood + instrument + tempo + scene）
   - 别和上一次 query 完全相同
   - 别加任何中文

reason 限 25 字内中文。"""


class ReflectionDecision(BaseModel):
    request_is_vibe_based: bool = Field(
        description=(
            "用户最新需求是否属于情绪/场景/曲风/抽象画面类（适合 CLAP）。"
            "如果用户点的是具体歌名/艺人/中文人名，设 False。"
        )
    )
    quality_ok: bool = Field(
        description=(
            "候选是否能交给 responder 收尾。"
            "request_is_vibe_based=False 时也必须设 True（让 cap 收尾，不重试）。"
        )
    )
    reason: str = Field(description="一句话理由，<=25 个中文字符", max_length=80)
    revised_query: str | None = Field(
        default=None,
        description=(
            "仅当 request_is_vibe_based=True 且 quality_ok=False 时填，"
            "英文音乐描述；其它情况留 null。"
        ),
    )


_REFLECTABLE_TOOLS = {"search_by_vibe", "recommend_like"}

# 按名找歌的工具：它们的 REFERENCE_NOT_FOUND 触发"换路重试"兜底（Bug A）。
# 复用 reflection_count 当统一重试上限，不另设计数器（docs/conversation_context.md §2.C）。
_NAME_TOOLS = {"play_track_by_name", "list_by_artist"}


def _last_tool_msg(state: DJState) -> tuple[str, str]:
    """返回本轮最后一条 ToolMessage 的 (name, content)；没有则 ("", "")。"""
    for msg in reversed(state.get("messages", [])):
        if isinstance(msg, ToolMessage):
            return (getattr(msg, "name", None) or ""), str(msg.content)
    return "", ""


def _last_tool_output(state: DJState) -> tuple[str, str, str | None]:
    """如果本轮最后一条 ToolMessage 来自可反思的工具，返回 (tool_name, raw, query)。

    可反思工具:
        - search_by_vibe   — 老歌内部检索，可触发 retry
        - recommend_like   — 曲库外新歌推荐，**不 retry**（Step 1 决策 1: 直接返回）

    其它（destructive 类）→ 返回 ("", "", None)，reflector early-exit。
    """
    msgs = state.get("messages", [])
    last_tool_msg: ToolMessage | None = None
    for msg in reversed(msgs):
        if isinstance(msg, ToolMessage):
            last_tool_msg = msg
            break
    if last_tool_msg is None:
        return "", "", None

    tool_name = getattr(last_tool_msg, "name", None) or ""
    if tool_name not in _REFLECTABLE_TOOLS:
        return "", "", None

    raw = str(last_tool_msg.content)
    # 取产生它的 tool_call 的 query 参数（recommend_like 用 reference 而非 query，
    # 这里只 search_by_vibe 才会回填）
    query: str | None = None
    target_call_id = getattr(last_tool_msg, "tool_call_id", None)
    for msg in reversed(msgs):
        tool_calls = getattr(msg, "tool_calls", None)
        if not tool_calls:
            continue
        for tc in tool_calls:
            name = tc.get("name") if isinstance(tc, dict) else getattr(tc, "name", "")
            tc_id = tc.get("id") if isinstance(tc, dict) else getattr(tc, "id", None)
            if name != "search_by_vibe":
                continue
            if target_call_id and tc_id and tc_id != target_call_id:
                continue
            args = tc.get("args") if isinstance(tc, dict) else getattr(tc, "args", {})
            query = (args or {}).get("query")
            break
        if query is not None:
            break
    return tool_name, raw, query


def _last_user_text(state: DJState) -> str:
    for msg in reversed(state.get("messages", [])):
        if isinstance(msg, HumanMessage):
            return str(msg.content)
    return ""


def make_reflector(
    provider: Provider | None = None,
    model: str | None = None,
) -> Callable[[DJState], dict]:
    """构造 reflector 节点（柯里化 — 闭包绑 LLM）。"""
    llm = get_llm(provider=provider, model=model, temperature=0.0)
    judge = llm.with_structured_output(ReflectionDecision)

    def reflector(state: DJState) -> dict:
        attempts = int(state.get("reflection_count") or 0)

        # ---- Bug A 兜底：按名找歌返回 REFERENCE_NOT_FOUND ----
        # 知名艺人却 not_found 多半是首选工具/query 没洗干净；用清洗后的 artist 槽位
        # 强制改走 list_by_artist 再试一次（reflector 出 note，planner 据此换工具）。
        name_tool, name_raw = _last_tool_msg(state)
        if name_tool in _NAME_TOOLS and name_raw.startswith("REFERENCE_NOT_FOUND"):
            pending = state.get("pending_request") or {}
            artist = (pending.get("artist") or "").strip()
            # 仅在 还有重试预算 + 有干净 artist + 上次不是已经 list_by_artist 时换路
            if attempts < MAX_REFLECTIONS and artist and name_tool != "list_by_artist":
                return {
                    "candidates": [],
                    "reflection_count": attempts + 1,
                    "reflection_note": f"艺人「{artist}」按 {name_tool} 没命中，改用 list_by_artist 重试",
                    "revised_query": None,
                    "reflection_action": "retry",
                }
            # 重试过仍失败 / 没 artist / 已是 list_by_artist → 交给 responder 用 DJ 口吻反问
            return {
                "candidates": [],
                "reflection_count": attempts,
                "reflection_note": "按名找歌未命中，转 responder 反问用户",
                "revised_query": None,
                "reflection_action": "ok",
            }

        tool_name, raw, prev_query = _last_tool_output(state)
        candidates = parse_candidates(raw) if raw else []

        # 没有工具输出 — 不应该走到这里，但保险起见放过
        if not raw:
            return {
                "candidates": [],
                "reflection_note": "no tool output",
                "revised_query": None,
                "reflection_action": "ok",
            }

        # recommend_like 永不 retry（Step 1 决策 1）— 候选不足由 tool 自己附说明
        if tool_name == "recommend_like":
            # REFERENCE_NOT_FOUND 时 raw 是单行错误信息，parse 出来是空
            note = "新歌推荐已就绪" if candidates else "无候选（reference 未解析或全部失败）"
            return {
                "candidates": candidates,
                "reflection_count": attempts,
                "reflection_note": note,
                "revised_query": None,
                "reflection_action": "ok",
            }

        # 已达最大重试次数 — 拿着现有候选去 responder
        if attempts >= MAX_REFLECTIONS:
            return {
                "candidates": candidates,
                "reflection_count": attempts,
                "reflection_note": f"已重试 {attempts} 次，停止反思",
                "revised_query": None,
                "reflection_action": "cap",
            }

        # LLM 判断（不再走快速通道直接 retry — 避免错把非 vibe 类需求当 vibe 反复 CLAP）
        # 0 候选 / 低相似度 仍传给 LLM 评估，但已经知道结果偏弱
        user_text = _last_user_text(state)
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
            f"# 用户最新一句\n{user_text}\n\n"
            f"# 上一次 search_by_vibe 的英文 query\n{prev_query or '(未知)'}\n\n"
            f"# 候选 Top-{min(8, len(candidates))}\n{candidates_preview}\n"
        )
        try:
            decision = judge.invoke([
                SystemMessage(content=REFLECTOR_SYSTEM_PROMPT),
                HumanMessage(content=judge_input),
            ])
        except Exception as e:
            # 反思失败别拖累主链路，放行
            return {
                "candidates": candidates,
                "reflection_count": attempts,
                "reflection_note": f"reflector LLM 异常，跳过: {type(e).__name__}",
                "revised_query": None,
                "reflection_action": "ok",
            }

        # 1. 用户需求根本不是 vibe 类（点了具体歌/艺人，CLAP 处理不了）→ cap
        #    给 planner 留 note，让它在 retry 路径下不会再选 search_by_vibe；
        #    但因为 action=cap 路由直接走 responder，主要作用是让 responder
        #    用 DJ 语气告诉用户"不应该这样找"或者干脆把候选呈现 + 提示
        if not decision.request_is_vibe_based:
            return {
                "candidates": candidates,
                "reflection_count": attempts,
                "reflection_note": (
                    decision.reason
                    or "用户需求不是 vibe 类，CLAP 检索不适用"
                ),
                "revised_query": None,
                "reflection_action": "cap",
            }

        # 2. vibe 类且候选 OK → 放行
        if decision.quality_ok:
            return {
                "candidates": candidates,
                "reflection_count": attempts,
                "reflection_note": decision.reason or "候选可用",
                "revised_query": None,
                "reflection_action": "ok",
            }

        # 3. vibe 类但候选偏弱 → retry，附 LLM 给的 revised_query
        return {
            "candidates": candidates,
            "reflection_count": attempts + 1,
            "reflection_note": (
                decision.reason
                or f"候选偏弱 (top_sim={top_sim:.2f})，重试"
            ),
            "revised_query": decision.revised_query,
            "reflection_action": "retry",
        }

    return reflector
