"""验证 LangGraph 1.x 流式 API。"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

from langchain_core.messages import AIMessageChunk, HumanMessage

from src.agent.graph import build_agent


async def test_stream_mode_messages() -> None:
    print("=== stream_mode='messages' ===")
    agent = build_agent()
    msg_count = 0
    async for chunk, metadata in agent.astream(
        {"messages": [HumanMessage(content="你好")]},
        stream_mode="messages",
    ):
        msg_count += 1
        node = (metadata or {}).get("langgraph_node", "-")
        text = ""
        if isinstance(chunk, AIMessageChunk):
            text = chunk.content if isinstance(chunk.content, str) else "?"
        if msg_count <= 10:
            print(f"  msg #{msg_count}  node={node}  text={repr(str(text)[:50])}")
    print(f"  → total messages = {msg_count}\n")


async def test_stream_modes_combined() -> None:
    """multi mode — 一次拿到 status + token。"""
    print("=== stream_mode=['updates', 'messages'] ===")
    agent = build_agent()
    async for stream_mode, payload in agent.astream(
        {"messages": [HumanMessage(content="你好")]},
        stream_mode=["updates", "messages"],
    ):
        if stream_mode == "updates":
            for node_name, _ in payload.items():
                print(f"  [updates] node finished: {node_name}")
        elif stream_mode == "messages":
            chunk, metadata = payload
            node = (metadata or {}).get("langgraph_node", "-")
            text = ""
            if isinstance(chunk, AIMessageChunk):
                text = chunk.content if isinstance(chunk.content, str) else "?"
            print(f"  [msg] node={node}  text={repr(str(text)[:40])}")


async def main() -> None:
    await test_stream_mode_messages()
    await test_stream_modes_combined()


if __name__ == "__main__":
    asyncio.run(main())
