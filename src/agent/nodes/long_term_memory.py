"""在每轮对话开始时捕获明确偏好，并加载可供 Agent 使用的长期记忆。"""

from __future__ import annotations

import asyncio
import logging
import os
import threading

from langchain_core.messages import HumanMessage

from src.agent.state import DJState
from src.services.memory import get_long_term_memories, record_explicit_preferences
from src.services.memory.file_memory import memory_command, recall_file_memory

log = logging.getLogger(__name__)
_db_read_lock = threading.Lock()


def _capture_in_worker(text: str | None):
    """长期记忆是增强项：上一次 DB 读取仍阻塞时，不再堆积工作线程。"""
    if not _db_read_lock.acquire(blocking=False):
        return []
    try:
        if text:
            record_explicit_preferences(text)
        return get_long_term_memories()
    finally:
        _db_read_lock.release()


async def long_term_memory_capture(state: DJState) -> dict:
    """不影响聊天主链：数据库暂时不可用时静默降级为没有长期记忆。"""
    user_messages = [
        message.text for message in reversed(state.get("messages", []))
        if isinstance(message, HumanMessage)
    ]
    context_id = state.get("archive_context_id")
    empty = {
        "long_term_memories": [], "memory_profile": "", "scene_memory": "",
        "scene_seed_ids": [], "memory_reply": None,
    }
    try:
        text = user_messages[0] if user_messages else ""
        timeout = float(os.environ.get("LONG_TERM_MEMORY_LOAD_TIMEOUT_SECONDS", "0.75"))
        if context_id:
            result = await asyncio.wait_for(
                asyncio.to_thread(recall_file_memory, text, context_id, user_messages[1:6]),
                timeout=max(0.05, timeout),
            )
            if result.get("memory_reply"):
                result.update(intent="chat", request_kind="chat")
            return result
        memories = await asyncio.wait_for(
            asyncio.to_thread(_capture_in_worker, text), timeout=max(0.05, timeout)
        )
        return {**empty, "long_term_memories": memories}
    except Exception as exc:  # noqa: BLE001
        log.warning("long-term memory capture skipped: %s", exc)
        if context_id and user_messages and memory_command(user_messages[0]):
            return {
                **empty, "intent": "chat", "request_kind": "chat",
                "memory_reply": "这句话已经存档，记忆文件正在等待更新。",
            }
        return empty


def format_file_memory(state: DJState) -> str:
    parts = []
    if profile := state.get("memory_profile"):
        parts.append(profile)
    if scene := state.get("scene_memory"):
        parts.append(
            "# 相关听歌经历\n以下是历史记录和来源，当作参考，当前请求优先。\n" + scene
        )
    return "\n\n".join(parts)
