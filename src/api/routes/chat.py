"""POST /chat/stream + POST /chat/resume — 把 LangGraph 跑成 SSE 流。

请求体：
    POST /api/chat/stream
        { "message": "想听点雨夜安静的歌", "thread_id": "optional" }

    POST /api/chat/resume   # HITL 用，继续被 interrupt 暂停的 thread
        { "thread_id": "...", "approved": bool, "reason": "可选" }

响应：text/event-stream，事件类型见 src/api/sse.py。

实现要点（LangGraph 1.x）：
- 用 `agent.astream(stream_mode=["updates","messages","custom"])` 同时拿：
  - updates  → 每个节点跑完返回的 dict（驱动 status / intent / tool_call / tool_result / reflection）
  - messages → AIMessageChunk + metadata（驱动 token 流式）
- thread_id 通过 config={"configurable": {"thread_id": tid}} 传，状态由 checkpointer 持久化，
  不再需要 SessionStore。
- 节点 interrupt() 后图会停在某个状态；__interrupt__ 会出现在 updates 里，
  此时推 SSE `interrupt` 事件，前端调 /chat/resume 继续。
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from typing import AsyncIterator

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    HumanMessage,
    ToolMessage,
)
from langgraph.types import Command
from pydantic import BaseModel, Field
from typing import Literal

from src.api import sse
from src.api.perception import enrich_candidates_with_perception

router = APIRouter()
log = logging.getLogger(__name__)
perf_log = logging.getLogger("mooddj.perf")


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    thread_id: str | None = None
    # 推荐来源模式（前端常驻开关）。缺省 discover —— 与前端默认一致，且对老客户端兼容。
    recommend_source: Literal["discover", "library"] = "discover"
    # 按键强制调工具（绕过 planner 选工具）。当前仅 "deep_discover"（"深度推荐"按钮 /
    # 地图种子篮子）。vibe / seed_track_ids 是它的参数；message 仅用于会话历史展示，
    # 不当 vibe 用（避免占位文案被解析成 vibe）。详见 docs/external_rec_cf.md §A。
    forced_tool: str | None = None
    vibe: str | None = None
    seed_track_ids: list[str] | None = None


class ResumeRequest(BaseModel):
    thread_id: str
    approved: bool
    reason: str | None = None


# 我们关心的节点白名单（其他子链路过滤掉，避免噪音）
_TRACKED_NODES = {
    "intent_router",
    "context_enricher",
    "planner",
    "executor",
    "reflector",
    "responder",
}


async def _run_stream(
    request: Request,
    agent_input,
    thread_id: str,
) -> AsyncIterator[bytes]:
    """共用的 astream → SSE 转换。

    `agent_input` 可以是 `{"messages": [...]}` 初次进入，也可以是 `Command(resume=...)` 续跑。
    """
    agent = request.app.state.agent
    config = {"configurable": {"thread_id": thread_id}}

    final_text_parts: list[str] = []
    saw_interrupt = False

    # ---- 每节点耗时埋点（updates 流逐节点完成时触发）----
    # 排查"点播一首歌要 10s"用：updates 在每个节点跑完时 emit，所以相邻 update 的
    # 时间差 ≈ 该节点耗时。t0=进 astream，t_prev=上一个节点完成时刻。
    # 看 backend 窗口里 logger "mooddj.perf" 的输出即可定位瓶颈节点。
    t0 = time.perf_counter()
    t_prev = t0

    try:
        async for stream_mode, payload in agent.astream(
            agent_input,
            config=config,
            stream_mode=["updates", "messages", "custom"],
        ):
            if await request.is_disconnected():
                break

            if stream_mode == "custom":
                # deep_discover 通过 get_stream_writer() 写的分阶段进度
                if isinstance(payload, dict) and payload.get("type") == "deep_progress":
                    yield sse.deep_progress(
                        payload.get("stage", ""), payload.get("detail", "")
                    ).encode()
                continue

            if stream_mode == "updates":
                # payload = {"node_name": {...}} 或 {"__interrupt__": (Interrupt, ...)}
                for node_name, node_output in payload.items():
                    if node_name in _TRACKED_NODES:
                        now = time.perf_counter()
                        perf_log.info(
                            "node=%s 本节点=%.2fs 累计=%.2fs",
                            node_name, now - t_prev, now - t0,
                        )
                        t_prev = now
                    if node_name == "__interrupt__":
                        # node_output 是 tuple[Interrupt, ...]，每个 Interrupt 有 .value
                        for itr in node_output:
                            val = getattr(itr, "value", None) or {}
                            yield sse.interrupt_event(
                                interrupt_id=getattr(itr, "id", "") or "",
                                tool_name=val.get("tool", "?"),
                                tool_args=val.get("args", {}),
                                summary=val.get("summary", "需要你确认"),
                            ).encode()
                        saw_interrupt = True
                        continue

                    if node_name not in _TRACKED_NODES:
                        continue

                    # 1. 节点完成事件
                    yield sse.status(node_name, "end").encode()

                    if not isinstance(node_output, dict):
                        continue

                    # 2. intent 事件
                    if node_name == "intent_router":
                        intent_value = node_output.get("intent")
                        if intent_value:
                            yield sse.intent(str(intent_value)).encode()

                    # 3. reflector 节点单独推 reflection 事件
                    if node_name == "reflector":
                        action = node_output.get("reflection_action") or "ok"
                        yield sse.reflection(
                            ok=action != "retry",
                            attempt=int(node_output.get("reflection_count") or 0),
                            note=str(node_output.get("reflection_note") or ""),
                            revised_query=node_output.get("revised_query"),
                        ).encode()

                    # 4. 新追加的 messages → tool_call / tool_result
                    for msg in node_output.get("messages") or []:
                        if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
                            for tc in msg.tool_calls:
                                tc_name = tc.get("name") if isinstance(tc, dict) else getattr(tc, "name", "?")
                                tc_args = tc.get("args") if isinstance(tc, dict) else getattr(tc, "args", {})
                                tc_id = tc.get("id") if isinstance(tc, dict) else getattr(tc, "id", None)
                                yield sse.tool_call(tc_name, tc_args or {}, tc_id).encode()

                        if isinstance(msg, ToolMessage):
                            raw = str(msg.content)
                            candidates = sse.parse_candidates(raw)
                            # 同步 DB 丢线程池，别阻塞 token 流式（F3）
                            candidates = await asyncio.to_thread(
                                enrich_candidates_with_perception, candidates
                            )
                            yield sse.tool_result(
                                name=getattr(msg, "name", "?"),
                                call_id=getattr(msg, "tool_call_id", None),
                                raw=raw,
                                candidates=candidates,
                            ).encode()

            elif stream_mode == "messages":
                chunk, metadata = payload
                node_name = (metadata or {}).get("langgraph_node")
                if node_name != "responder":
                    continue
                text = _chunk_text(chunk)
                if text:
                    final_text_parts.append(text)
                    yield sse.token(text).encode()

        # 收尾：合并 token 成最终 message 事件（前端写入历史滚动区）
        if not saw_interrupt:
            full_text = "".join(final_text_parts)
            if not full_text:
                # 从 checkpointer 取最后一条 AI 消息（responder 走 invoke 而不流式的兜底）
                snapshot = await agent.aget_state(config)
                if snapshot and snapshot.values:
                    msgs = snapshot.values.get("messages") or []
                    last_ai = next(
                        (m for m in reversed(msgs) if isinstance(m, AIMessage)),
                        None,
                    )
                    if last_ai is not None:
                        full_text = _ai_message_text(last_ai)
            if full_text:
                yield sse.message(full_text).encode()

        yield sse.done(thread_id).encode()

    except Exception as e:
        yield sse.error(str(e), type(e).__name__).encode()


def _chunk_text(chunk) -> str:
    """从 AIMessageChunk 里抠出纯文本（content 可能是 str 或 block list）。"""
    if chunk is None:
        return ""
    if isinstance(chunk, AIMessageChunk):
        content = chunk.content
    else:
        content = getattr(chunk, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
            elif isinstance(block, str):
                parts.append(block)
        return "".join(parts)
    return ""


def _ai_message_text(msg: AIMessage) -> str:
    if isinstance(msg.content, str):
        return msg.content
    if isinstance(msg.content, list):
        parts = []
        for block in msg.content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        return "".join(parts)
    return ""


@router.post("/chat/stream")
async def chat_stream(req: ChatRequest, request: Request):
    thread_id = req.thread_id or uuid.uuid4().hex[:12]
    # recommend_source 每轮带入并覆盖 state（前端开关是当下意图，不沿用旧轮）。
    agent_input = {
        "messages": [HumanMessage(content=req.message)],
        "recommend_source": req.recommend_source,
    }
    # 按键强制调工具（深度推荐）：注入 state，planner 据此短路构造 tool_call。
    if req.forced_tool:
        agent_input["forced_tool"] = req.forced_tool
        agent_input["forced_vibe"] = req.vibe
        agent_input["seed_track_ids"] = req.seed_track_ids

    return StreamingResponse(
        _run_stream(request, agent_input, thread_id),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


@router.post("/chat/resume")
async def chat_resume(req: ResumeRequest, request: Request):
    """HITL：用户对 interrupt 给出 approve/reject，恢复 thread。"""
    agent_input = Command(resume={"approved": req.approved, "reason": req.reason})
    return StreamingResponse(
        _run_stream(request, agent_input, req.thread_id),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


@router.get("/chat/{thread_id}/history")
async def chat_history(thread_id: str, request: Request):
    """返回某个 thread 的完整对话历史（给前端历史滚动区用）。

    从 PostgresSaver 取最新 snapshot，不再用进程内存。
    """
    agent = request.app.state.agent
    config = {"configurable": {"thread_id": thread_id}}
    snapshot = await agent.aget_state(config)
    if not snapshot or not snapshot.values:
        raise HTTPException(404, "thread not found")
    msgs = snapshot.values.get("messages") or []
    out = []
    for m in msgs:
        if isinstance(m, HumanMessage):
            out.append({"role": "user", "content": str(m.content)})
        elif isinstance(m, AIMessage):
            text = _ai_message_text(m)
            if text:
                out.append({"role": "assistant", "content": text})
    return {"thread_id": thread_id, "messages": out}
