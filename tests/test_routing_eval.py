"""路由 eval 的 pytest 阈值包装。

LLM 输出有非确定性，单条用例硬断言会 flaky，所以这里断言的是**整层通过率 ≥ 阈值**，
失败时把不通过的用例列出来。日常调 prompt 看逐条明细请用计分器：
    python -m evals.run_routing

无 API key 的环境（如 CI 未配凭证）自动 skip，不让套件红。
"""

from __future__ import annotations

import pytest

from evals.harness import (
    load_cases,
    missing_api_key,
    pass_rate,
    run_intent_cases,
    run_planner_cases,
)

# 阈值：留出 LLM 抖动余量。低于此 = 大概率真退化，应排查。
INTENT_THRESHOLD = 0.85
PLANNER_THRESHOLD = 0.80

pytestmark = pytest.mark.skipif(
    missing_api_key() is not None,
    reason=f"路由 eval 需要 LLM API key：{missing_api_key()}",
)


def _format_failures(results) -> str:
    return "\n".join(
        f"  ✗ {r.id}: {r.error or r.detail}" for r in results if not r.passed
    )


def test_intent_routing_pass_rate():
    results = run_intent_cases(load_cases("routing_intent.yaml"))
    rate = pass_rate(results)
    assert rate >= INTENT_THRESHOLD, (
        f"意图层通过率 {rate:.0%} < 阈值 {INTENT_THRESHOLD:.0%}\n"
        + _format_failures(results)
    )


def test_planner_tool_selection_pass_rate():
    results = run_planner_cases(load_cases("routing_planner.yaml"))
    rate = pass_rate(results)
    assert rate >= PLANNER_THRESHOLD, (
        f"规划层通过率 {rate:.0%} < 阈值 {PLANNER_THRESHOLD:.0%}\n"
        + _format_failures(results)
    )
