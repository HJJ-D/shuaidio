"""Reflector 反思行为 eval 的 pytest 阈值守门。

断言反思动作分支（ok / retry / cap）的通过率 ≥ 阈值。
无 API key 自动 skip。逐条明细：python -m evals.run --suite reflector
"""

from __future__ import annotations

import pytest

from evals.harness import load_cases, missing_api_key, pass_rate, run_reflector_cases

REFLECTOR_THRESHOLD = 0.80

pytestmark = pytest.mark.skipif(
    missing_api_key() is not None,
    reason=f"reflector eval 需要 LLM API key：{missing_api_key()}",
)


def test_reflector_action_pass_rate():
    results = run_reflector_cases(load_cases("reflector_behavior.yaml"))
    rate = pass_rate(results)
    failures = "\n".join(
        f"  ✗ {r.id}: {r.error or r.detail}" for r in results if not r.passed
    )
    assert rate >= REFLECTOR_THRESHOLD, (
        f"Reflector 通过率 {rate:.0%} < 阈值 {REFLECTOR_THRESHOLD:.0%}\n" + failures
    )
