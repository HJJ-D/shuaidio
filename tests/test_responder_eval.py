"""Responder 接地性 + 人格 eval 的 pytest 阈值守门。

断言整套通过率 ≥ 阈值（每条 = grounding judge 不脑补候选外的歌 + 人格底线）。
无 API key 自动 skip。逐条明细：python -m evals.run --suite responder
"""

from __future__ import annotations

import pytest

from evals.harness import load_cases, missing_api_key, pass_rate, run_responder_cases

RESPONDER_THRESHOLD = 0.80

pytestmark = pytest.mark.skipif(
    missing_api_key() is not None,
    reason=f"responder eval 需要 LLM API key：{missing_api_key()}",
)


def test_responder_grounding_pass_rate():
    results = run_responder_cases(load_cases("responder_grounding.yaml"))
    rate = pass_rate(results)
    failures = "\n".join(
        f"  ✗ {r.id}: {r.error or r.detail}" for r in results if not r.passed
    )
    assert rate >= RESPONDER_THRESHOLD, (
        f"Responder 通过率 {rate:.0%} < 阈值 {RESPONDER_THRESHOLD:.0%}\n" + failures
    )
