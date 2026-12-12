"""SSE 事件协议与格式化。

事件类型（与前端 EventSource 监听一一对应）:
- status        节点进入/离开（intent_router / planner / executor / responder ...）
- intent        意图分类结果
- tool_call     工具调用即将开始
- tool_result   工具返回（candidates 解析为结构化）
- queue         通过反思并发布的当前候选队列
- reflection    reflector 节点判定结果（ok / 重试 / 放弃）
- quality       推荐工具的统一质量报告
- interrupt     HITL 拦截，等用户确认（destructive tool）
- token         responder 流式 token
- message       完整一条 AI 消息（responder 跑完）
- done          本轮结束
- error         异常

格式遵循 SSE 标准：每条事件以 `event: <type>\\ndata: <json>\\n\\n` 结尾。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from src.agent.candidates import parse_candidates  # re-export 给历史调用方


@dataclass
class SSEEvent:
    event: str
    data: dict[str, Any]

    def encode(self) -> bytes:
        payload = json.dumps(self.data, ensure_ascii=False)
        return f"event: {self.event}\ndata: {payload}\n\n".encode("utf-8")


def status(node: str, phase: str) -> SSEEvent:
    return SSEEvent("status", {"node": node, "phase": phase})


def intent(value: str) -> SSEEvent:
    return SSEEvent("intent", {"intent": value})


def tool_call(name: str, args: dict[str, Any], call_id: str | None) -> SSEEvent:
    return SSEEvent("tool_call", {"name": name, "args": args, "id": call_id})


def tool_result(name: str, call_id: str | None, raw: str, candidates: list[dict]) -> SSEEvent:
    return SSEEvent(
        "tool_result",
        {"name": name, "id": call_id, "candidates": candidates, "raw_preview": raw[:200]},
    )


def queue(
    tool: str, vibe_query: str | None, candidates: list[dict], *, context_id: str | None = None
) -> SSEEvent:
    data = {"tool": tool, "vibe_query": vibe_query, "candidates": candidates}
    if context_id:
        data["context_id"] = context_id
    return SSEEvent("queue", data)


def token(text: str) -> SSEEvent:
    return SSEEvent("token", {"text": text})


def message(content: str) -> SSEEvent:
    return SSEEvent("message", {"role": "assistant", "content": content})


def done(thread_id: str) -> SSEEvent:
    return SSEEvent("done", {"thread_id": thread_id})


def error(message_text: str, type_name: str) -> SSEEvent:
    return SSEEvent("error", {"message": message_text, "type": type_name})


def deep_progress(stage: str, detail: str = "") -> SSEEvent:
    """deep_discover 分阶段进度（耗时较长，前端显示"选种子/召回/校验/生成"）。"""
    return SSEEvent("deep_progress", {"stage": stage, "detail": detail})


def reflection(
    ok: bool,
    attempt: int,
    note: str,
    revised_query: str | None = None,
) -> SSEEvent:
    return SSEEvent(
        "reflection",
        {"ok": ok, "attempt": attempt, "note": note, "revised_query": revised_query},
    )


def quality(report: dict[str, Any]) -> SSEEvent:
    return SSEEvent("quality", report)


def interrupt_event(
    interrupt_id: str,
    tool_name: str,
    tool_args: dict[str, Any],
    summary: str,
) -> SSEEvent:
    """HITL 拦截事件 — 前端弹确认 dialog，用户点 confirm 后调 /chat/resume。"""
    return SSEEvent(
        "interrupt",
        {
            "interrupt_id": interrupt_id,
            "tool": tool_name,
            "args": tool_args,
            "summary": summary,
        },
    )


__all__ = [
    "SSEEvent",
    "status",
    "intent",
    "tool_call",
    "tool_result",
    "queue",
    "reflection",
    "quality",
    "deep_progress",
    "interrupt_event",
    "token",
    "message",
    "done",
    "error",
    "parse_candidates",
]
