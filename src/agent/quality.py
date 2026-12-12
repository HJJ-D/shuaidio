"""推荐工具统一质量报告。

工具返回文本继续供 Responder 阅读；QualityReport 作为独立结构化状态供
Reflector、SSE 和 eval 使用，避免从自然语言 note 反推质量信号。
"""

from __future__ import annotations

import contextvars
import math
from typing import Literal, TypedDict

from src.agent.candidates import parse_candidates

QualityStatus = Literal["pass", "review", "fail", "not_applicable"]
ScoreKind = Literal["cosine", "collaborative", "ordered", "none"]


class QualityReport(TypedDict):
    tool: str
    status: QualityStatus
    candidate_count: int
    requested_count: int
    score_kind: ScoreKind
    top_score: float | None
    mean_top3_score: float | None
    resolution_rate: float | None
    embedding_coverage: float | None
    hard_constraints: dict[str, bool]
    flags: list[str]
    needs_semantic_review: bool
    retryable: bool


_DETAIL_SINK: contextvars.ContextVar[list[tuple[str, dict]] | None] = (
    contextvars.ContextVar("quality_detail_sink", default=None)
)


def set_quality_detail_sink(sink: list[tuple[str, dict]]) -> contextvars.Token:
    return _DETAIL_SINK.set(sink)


def reset_quality_detail_sink(token: contextvars.Token) -> None:
    _DETAIL_SINK.reset(token)


def record_quality_details(tool: str, **details) -> None:  # noqa: ANN003
    """推荐工具记录只有其内部才知道的指标；脱离 Agent 调用时静默忽略。"""
    sink = _DETAIL_SINK.get()
    if sink is not None:
        sink.append((tool, details))


_CONFIG: dict[str, tuple[ScoreKind, bool, bool]] = {
    "search_by_vibe": ("cosine", True, True),
    "discover_by_vibe": ("cosine", True, True),
    "recommend_like": ("cosine", True, False),
    "recommend_for_me": ("ordered", False, False),
    "deep_discover": ("collaborative", False, False),
    "pick_random_from_library": ("none", False, False),
    "list_by_artist": ("ordered", False, False),
}


def build_quality_report(
    tool: str,
    raw: str,
    args: dict,
    details: dict | None = None,
) -> QualityReport:
    """从统一输出格式和工具内部指标构造 QualityReport。"""
    details = details or {}
    candidates = parse_candidates(raw)
    requested = int(args.get("top_k") or details.get("requested_count") or 0)
    score_kind, semantic_review, retryable = _CONFIG.get(
        tool, ("none", False, False)
    )
    scores = [
        float(candidate["similarity"])
        for candidate in candidates
        if float(candidate["similarity"]) >= 0
        and math.isfinite(float(candidate["similarity"]))
    ]
    scores.sort(reverse=True)

    flags = list(details.get("flags") or [])
    if not candidates:
        flags.append("no_candidates")
    elif requested and len(candidates) < min(requested, 3):
        flags.append("too_few_candidates")
    if score_kind == "cosine" and candidates and not scores:
        flags.append("scores_unavailable")
    if score_kind == "cosine" and scores and scores[0] < 0.20:
        flags.append("low_top_similarity")

    hard_constraints = dict(details.get("hard_constraints") or {})
    hard_failed = any(not passed for passed in hard_constraints.values())
    if hard_failed or "no_candidates" in flags:
        status: QualityStatus = "fail"
    elif flags:
        status = "review"
    elif tool in _CONFIG:
        status = "pass"
    else:
        status = "not_applicable"

    return {
        "tool": tool,
        "status": status,
        "candidate_count": len(candidates),
        "requested_count": requested,
        "score_kind": score_kind,
        "top_score": scores[0] if scores else None,
        "mean_top3_score": sum(scores[:3]) / len(scores[:3]) if scores else None,
        "resolution_rate": details.get("resolution_rate"),
        "embedding_coverage": details.get("embedding_coverage"),
        "hard_constraints": hard_constraints,
        "flags": list(dict.fromkeys(flags)),
        "needs_semantic_review": semantic_review,
        "retryable": retryable,
    }


def latest_details(sink: list[tuple[str, dict]], tool: str) -> dict:
    for recorded_tool, details in reversed(sink):
        if recorded_tool == tool:
            return details
    return {}
