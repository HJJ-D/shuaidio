"""MoodDJ 离线 eval 计分器（统一入口）。

用法（仓库根目录）：
    D:/Anaconda3/envs/llm/python.exe -m evals.run                  # 跑全部
    D:/Anaconda3/envs/llm/python.exe -m evals.run --suite routing  # 仅路由（intent+planner）
    D:/Anaconda3/envs/llm/python.exe -m evals.run --suite responder
    D:/Anaconda3/envs/llm/python.exe -m evals.run --suite reflector

需要当前 LLM provider 的 API key（默认 google → GOOGLE_API_KEY，自动读根 .env）。
退出码：0 全过 / 1 有失败 / 2 缺 key 跳过。
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter

from evals.harness import (
    CaseResult,
    load_cases,
    missing_api_key,
    resolved_provider,
    run_intent_cases,
    run_planner_cases,
    run_reflector_cases,
    run_responder_cases,
)


def _print_section(title: str, results: list[CaseResult]) -> tuple[int, int]:
    passed = sum(1 for r in results if r.passed)
    total = len(results)
    pct = f"{passed / total * 100:.0f}%" if total else "—"
    print(f"\n=== {title} === {passed}/{total} ({pct})")
    for r in results:
        if r.error:
            print(f"  ⚠ {r.id}  ERROR: {r.error}")
        elif r.passed:
            print(f"  ✓ {r.id}")
        else:
            print(f"  ✗ {r.id}  — {r.detail}")
    return passed, total


def _print_intent_confusion(results: list[CaseResult]) -> None:
    confusion = Counter(
        (r.expected, r.got)
        for r in results
        if not r.passed and not r.error and r.expected and r.got and r.expected != r.got
    )
    if not confusion:
        return
    print("  ── intent 错判方向 ──")
    for (exp, got), n in confusion.most_common():
        print(f"     {exp} → {got}  ×{n}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MoodDJ 离线 eval 计分器")
    parser.add_argument(
        "--suite",
        choices=["routing", "responder", "reflector", "all"],
        default="all",
        help="跑哪个套件（默认 all）。routing = intent + planner 两层。",
    )
    args = parser.parse_args(argv)

    miss = missing_api_key()
    if miss:
        print(f"[跳过] 缺少 {miss} 的 API key —— eval 需要真实调用 LLM。")
        return 2

    print(f"provider = {resolved_provider()}")
    total_pass = total_all = 0

    def _acc(p: int, t: int) -> None:
        nonlocal total_pass, total_all
        total_pass += p
        total_all += t

    if args.suite in ("routing", "all"):
        res = run_intent_cases(load_cases("routing_intent.yaml"))
        _acc(*_print_section("意图层 intent_router（intent + 槽位）", res))
        _print_intent_confusion(res)
        _acc(*_print_section(
            "规划层 planner（工具选择）",
            run_planner_cases(load_cases("routing_planner.yaml")),
        ))

    if args.suite in ("responder", "all"):
        _acc(*_print_section(
            "Responder 接地性 + 人格（grounding judge）",
            run_responder_cases(load_cases("responder_grounding.yaml")),
        ))

    if args.suite in ("reflector", "all"):
        _acc(*_print_section(
            "Reflector 反思行为（动作分支）",
            run_reflector_cases(load_cases("reflector_behavior.yaml")),
        ))

    pct = f"{total_pass / total_all * 100:.0f}%" if total_all else "—"
    print(f"\n总计 {total_pass}/{total_all} ({pct})")
    return 0 if total_pass == total_all else 1


if __name__ == "__main__":
    sys.exit(main())
