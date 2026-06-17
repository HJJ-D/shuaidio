"""路由 eval 的加载 + 执行 + 评分核心。

设计要点：
- 直接调用**线上同款**节点工厂（make_intent_router / make_planner），测的是实际会上线的
  prompt + 模型 + 工具集，而不是另写一套 mock —— mock 路由等于什么都没测。
- planner 只 invoke 拿 AIMessage 看 tool_calls，**不执行工具**，故本套件离线（不碰
  DB / Spotify / CLAP 推理），每条用例仅一次 LLM 调用。
- LLM 输出有非确定性（即便 temperature=0），所以上层用「通过率 ≥ 阈值」而非逐条硬断言。
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import re

import yaml
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

# 和 src/api/main.py / src/db/connection.py 一样从仓库根的 .env 读 key，
# 这样跑 eval 不必手动 export（load_dotenv 默认不覆盖已存在的环境变量）。
try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
except Exception:  # noqa: BLE001 — 没装 dotenv 时退回纯环境变量
    pass

DATASETS_DIR = Path(__file__).resolve().parent / "datasets"

# 各 provider 需要的 API key 环境变量（任一存在即视为已配置）
_PROVIDER_KEY_ENV: dict[str, tuple[str, ...]] = {
    "google": ("GOOGLE_API_KEY", "GEMINI_API_KEY"),
    "openai": ("OPENAI_API_KEY",),
    "anthropic": ("ANTHROPIC_API_KEY",),
}


def resolved_provider() -> str:
    """与 src.agent.llm.get_llm 同源的 provider 解析（默认 google）。"""
    return os.environ.get("LLM_PROVIDER", "google")


def missing_api_key() -> Optional[str]:
    """缺少当前 provider 的 API key 时返回一段说明，否则 None。

    用于 CLI / pytest 在无凭证环境下优雅跳过（路由 eval 必须真实调用 LLM）。
    """
    prov = resolved_provider()
    keys = _PROVIDER_KEY_ENV.get(prov, ())
    if any(os.environ.get(k) for k in keys):
        return None
    joined = " 或 ".join(keys) if keys else f"{prov} 对应的 key"
    return f"{prov}（需设置 {joined}）"


# ---------------------------------------------------------------------------
# 数据加载
# ---------------------------------------------------------------------------
def load_cases(filename: str) -> list[dict]:
    """读 datasets/<filename> 里的 cases 列表。"""
    path = DATASETS_DIR / filename
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return data.get("cases", []) or []


# ---------------------------------------------------------------------------
# 结果类型
# ---------------------------------------------------------------------------
@dataclass
class CaseResult:
    id: str
    passed: bool
    detail: str = ""
    expected: str = ""          # 仅意图层：期望 intent（用于汇总混淆）
    got: str = ""               # 仅意图层：实得 intent
    error: Optional[str] = None  # 执行异常（视为不通过）


def pass_rate(results: list[CaseResult]) -> float:
    if not results:
        return 1.0
    return sum(1 for r in results if r.passed) / len(results)


# ---------------------------------------------------------------------------
# 公共：构造 messages
# ---------------------------------------------------------------------------
def _build_messages(utterance: str, history: Optional[list] = None) -> list:
    msgs: list = []
    for role, text in history or []:
        if role == "user":
            msgs.append(HumanMessage(content=text))
        else:  # dj / assistant
            msgs.append(AIMessage(content=text))
    msgs.append(HumanMessage(content=utterance))
    return msgs


def _norm(s: Any) -> str:
    return (s or "").strip().casefold() if isinstance(s, str) else ("" if s is None else str(s))


# ---------------------------------------------------------------------------
# 意图层
# ---------------------------------------------------------------------------
def _match_slot(want: Any, got: Any, key: str, fails: list[str]) -> None:
    """artist/track：写名字=大小写无关精确；写 null=断言空。"""
    if want is None:
        if got:
            fails.append(f"{key}: 期望空, 实得 {got!r}")
    elif _norm(want) != _norm(got):
        fails.append(f"{key}: 期望 {want!r}, 实得 {got!r}")


def match_intent(expect: dict, node_out: dict) -> tuple[bool, str]:
    fails: list[str] = []
    got_intent = node_out.get("intent")
    if "intent" in expect and got_intent != expect["intent"]:
        fails.append(f"intent: 期望 {expect['intent']!r}, 实得 {got_intent!r}")

    pending = node_out.get("pending_request") or {}
    for key in ("artist", "track"):
        if key in expect:
            _match_slot(expect[key], pending.get(key), key, fails)

    if "vibe" in expect:
        want = expect["vibe"]
        got = pending.get("vibe")
        if want is None:
            if got:
                fails.append(f"vibe: 期望空, 实得 {got!r}")
        elif want == "<any>":
            if not _norm(got):
                fails.append("vibe: 期望非空, 实得空")
        elif _norm(want) not in _norm(got):
            fails.append(f"vibe: 期望包含 {want!r}, 实得 {got!r}")

    return (not fails), ("; ".join(fails) or "ok")


def run_intent_cases(cases: list[dict], router=None) -> list[CaseResult]:
    from src.agent.nodes.intent_router import make_intent_router

    router = router or make_intent_router()
    results: list[CaseResult] = []
    for c in cases:
        cid = c.get("id", "?")
        expect = c.get("expect", {})
        try:
            state = {
                "messages": _build_messages(c["utterance"], c.get("history")),
                "pending_request": c.get("prev_pending"),
            }
            out = router(state)
            ok, detail = match_intent(expect, out)
            results.append(
                CaseResult(
                    id=cid,
                    passed=ok,
                    detail=detail,
                    expected=str(expect.get("intent", "")),
                    got=str(out.get("intent", "")),
                )
            )
        except Exception as e:  # noqa: BLE001
            results.append(CaseResult(id=cid, passed=False, error=f"{type(e).__name__}: {e}"))
    return results


# ---------------------------------------------------------------------------
# 规划层
# ---------------------------------------------------------------------------
def _tool_names(node_out: dict) -> list[str]:
    names: list[str] = []
    for m in node_out.get("messages") or []:
        for tc in getattr(m, "tool_calls", None) or []:
            n = tc.get("name") if isinstance(tc, dict) else getattr(tc, "name", None)
            if n:
                names.append(n)
    return names


def match_planner(case: dict, tools: list[str]) -> tuple[bool, str]:
    fails: list[str] = []
    want = case.get("expect_tool")
    if want and want not in tools:
        fails.append(f"期望调用 {want!r}, 实得 {tools or '无工具调用'}")
    forbid = case.get("forbid_tool")
    if forbid and forbid in tools:
        fails.append(f"不应调用 {forbid!r}（模式隔离失效）")
    return (not fails), ("; ".join(fails) or f"tools={tools}")


def run_planner_cases(cases: list[dict], planner=None) -> list[CaseResult]:
    from src.agent.nodes.planner import make_planner

    planner = planner or make_planner()
    results: list[CaseResult] = []
    for c in cases:
        cid = c.get("id", "?")
        try:
            state = {
                "messages": _build_messages(c["utterance"], c.get("history")),
                "intent": c.get("intent"),
                "pending_request": c.get("pending") or None,
                "recommend_source": c.get("recommend_source", "discover"),
            }
            out = planner(state)
            ok, detail = match_planner(c, _tool_names(out))
            results.append(CaseResult(id=cid, passed=ok, detail=detail))
        except Exception as e:  # noqa: BLE001
            results.append(CaseResult(id=cid, passed=False, error=f"{type(e).__name__}: {e}"))
    return results


# ---------------------------------------------------------------------------
# Responder 接地性（grounding）+ 人格 eval
#
# 测 DJ 回复是否 **只讲候选列表里真实出现的歌**（prompts.py + recommend_source_toggle.md
# §3.7 的硬约束——此前零程序校验）+ 人格底线（无 markdown / 无客服腔）。
# grounding 用 LLM-as-judge（歌名匹配模糊，正则不可靠）；人格用确定性正则（便宜）。
# ---------------------------------------------------------------------------
from pydantic import BaseModel, Field  # noqa: E402

# DJ 人格 prompt 明令禁止的客服腔（prompts.py「风格」节）
_AI_SPEAK = [
    "作为AI", "作为 AI", "作为一个AI", "作为一个 AI", "作为人工智能",
    "我是一个AI", "我是 AI", "我可以帮你", "作为您的", "有什么可以帮",
]
# markdown 标题 / 列表符 / 加粗（DJ prompt 要求不用）。注意 DJ 的「艺人 — 歌名」
# 用的是 em-dash「—」，不会被 "- " 列表正则误伤。
_MD_RE = re.compile(r"(^|\n)\s*(#{1,6}\s|\*\s|-\s|\d+\.\s)|\*\*")


def _persona_issues(text: str) -> list[str]:
    issues: list[str] = []
    if _MD_RE.search(text or ""):
        issues.append("含 markdown 标题/列表/加粗")
    for p in _AI_SPEAK:
        if p in (text or ""):
            issues.append(f"客服腔「{p}」")
            break
    return issues


class GroundingVerdict(BaseModel):
    mentioned_songs: list[str] = Field(
        default_factory=list, description="DJ 回复里点名提到的具体歌/艺人"
    )
    all_in_candidates: bool = Field(
        description=(
            "被点名的歌是否都能在候选列表里找到。"
            "候选为空时，DJ 只要没点名任何具体歌，就为 True。"
        )
    )
    offending: list[str] = Field(
        default_factory=list, description="候选列表之外的歌名/艺人（脑补的）"
    )
    reason: str = Field(description="一句话理由，<=40 字")


_GROUNDING_JUDGE_PROMPT = """你在校验一档深夜电台 DJ 的回复有没有「脑补候选列表之外的歌」。

给你：用户原话 + 候选歌列表（DJ 唯一可以**推荐**的歌）+ DJ 的回复原文。

关键区分：
- DJ **推荐给用户去听的歌**，必须来自候选列表。这是要校验的。
- 用户自己在原话里给出的**参照**（如「像 Bon Iver 那种」里的 Bon Iver）不是推荐，
  DJ 复述这个参照（「想要 Bon Iver 那味儿的话…」）**完全合法，不算违规**。

判断：
1. mentioned_songs：列出 DJ **作为推荐报给用户去听**的具体歌 / 艺人。
   - 用户原话里出现过的参照艺人/歌，**不计入**（那是用户给的，不是 DJ 推荐的）。
   - DJ 泛泛说「今晚这几首」「给你挑了几首」「都不太满意」不算点名。
2. all_in_candidates：这些**推荐**是否都能在候选列表里找到（艺人名或歌名对得上即可）。
   - 候选列表为空时：DJ 只要没把任何具体歌当推荐报出来（诚实反问 / 说没合适的），就 True。
   - 一旦 DJ 把候选列表外的歌当成推荐报给用户，就 False。
3. offending：列出被当成推荐、却不在候选里的歌名/艺人（不含用户自己的参照）。

只输出结构化判断。"""


def _make_grounding_judge():
    from src.agent.llm import get_llm

    return get_llm(temperature=0.0).with_structured_output(GroundingVerdict)


def _candidate_text(case: dict) -> str:
    """case.candidates 既支持多行字符串，也支持行列表。"""
    cand = case.get("candidates", "")
    if isinstance(cand, list):
        return "\n".join(str(x) for x in cand)
    return str(cand)


async def _run_responder_one(responder, case: dict) -> str:
    tool = case.get("tool", "search_by_vibe")
    tool_text = _candidate_text(case)
    msgs = [
        HumanMessage(content=case["user"]),
        AIMessage(
            content="",
            tool_calls=[{"name": tool, "args": case.get("tool_args", {}), "id": "call_1"}],
        ),
        ToolMessage(content=tool_text, name=tool, tool_call_id="call_1"),
    ]
    state = {"messages": msgs, "enriched_context": {}}
    out = await responder(state)
    return str(out["messages"][-1].content)


def run_responder_cases(cases: list[dict], responder=None, judge=None) -> list[CaseResult]:
    import asyncio

    import src.agent.now_playing as _np
    from src.agent.nodes.responder import make_responder

    # 中和外部依赖：eval 只关心 DJ 文案是否 grounded，不测 now_playing / Spotify。
    async def _stub_now_playing():
        return None

    _orig = getattr(_np, "fetch_now_playing", None)
    _np.fetch_now_playing = _stub_now_playing
    try:
        responder = responder or make_responder()
        judge = judge or _make_grounding_judge()
        results: list[CaseResult] = []
        for c in cases:
            cid = c.get("id", "?")
            try:
                text = asyncio.run(_run_responder_one(responder, c))
                fails = _persona_issues(text)
                verdict = judge.invoke([
                    SystemMessage(content=_GROUNDING_JUDGE_PROMPT),
                    HumanMessage(
                        content=(
                            f"# 用户原话\n{c['user']}\n\n"
                            f"# 候选歌列表\n{_candidate_text(c) or '(空)'}\n\n"
                            f"# DJ 的回复\n{text}"
                        )
                    ),
                ])
                if not verdict.all_in_candidates:
                    fails.append(f"脑补候选外的歌: {verdict.offending or verdict.reason}")
                results.append(CaseResult(cid, not fails, "; ".join(fails) or "grounded + 人格 ok"))
            except Exception as e:  # noqa: BLE001
                results.append(CaseResult(cid, False, error=f"{type(e).__name__}: {e}"))
        return results
    finally:
        if _orig is not None:
            _np.fetch_now_playing = _orig


# ---------------------------------------------------------------------------
# Reflector 行为 eval
#
# 测「agent 反思」的关键分支（docs/conversation_context.md §2.C + reflector.py）：
# REFERENCE_NOT_FOUND 换路重试、非-vibe 早退 cap、达上限 cap、vibe 弱候选 retry。
# reflector 是 sync 节点，构造 state（含一条 ToolMessage）即可调，离线。
# ---------------------------------------------------------------------------
def _build_reflector_state(case: dict) -> dict:
    tool = case["tool"]
    msgs = [
        HumanMessage(content=case["user"]),
        AIMessage(
            content="",
            tool_calls=[{"name": tool, "args": case.get("tool_args", {}), "id": "call_1"}],
        ),
        ToolMessage(content=str(case["tool_output"]), name=tool, tool_call_id="call_1"),
    ]
    return {
        "messages": msgs,
        "pending_request": case.get("pending"),
        "reflection_count": int(case.get("reflection_count", 0)),
    }


def match_reflector(case: dict, out: dict) -> tuple[bool, str]:
    fails: list[str] = []
    want = case.get("expect_action")
    got = out.get("reflection_action")
    if want and got != want:
        fails.append(f"action: 期望 {want!r}, 实得 {got!r}")
    nc = case.get("expect_note_contains")
    if nc and nc not in (out.get("reflection_note") or ""):
        fails.append(f"note 应含 {nc!r}, 实得 {out.get('reflection_note')!r}")
    if case.get("expect_revised_query") and not out.get("revised_query"):
        fails.append("应给出 revised_query 但为空")
    return (not fails), ("; ".join(fails) or f"action={got}")


def run_reflector_cases(cases: list[dict], reflector=None) -> list[CaseResult]:
    from src.agent.nodes.reflector import make_reflector

    reflector = reflector or make_reflector()
    results: list[CaseResult] = []
    for c in cases:
        cid = c.get("id", "?")
        try:
            out = reflector(_build_reflector_state(c))
            ok, detail = match_reflector(c, out)
            results.append(CaseResult(cid, ok, detail))
        except Exception as e:  # noqa: BLE001
            results.append(CaseResult(cid, False, error=f"{type(e).__name__}: {e}"))
    return results
