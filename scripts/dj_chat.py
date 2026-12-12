"""与 MoodDJ 在终端对话。

前置：
    docker compose up -d postgres   # 或 docker start mooddj-postgres
    .env 里设好 ANTHROPIC_API_KEY 或 OPENAI_API_KEY

用法：
    python scripts/dj_chat.py                   # 默认 Anthropic
    python scripts/dj_chat.py --provider openai
    python scripts/dj_chat.py --provider anthropic --model claude-sonnet-4-6

退出：空行或 Ctrl+C。
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Windows 控制台默认 GBK，CJK 字符会乱码；强制 stdout/stderr 走 UTF-8
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tracers.langchain import wait_for_all_tracers

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

from src.agent.graph import build_agent  # noqa: E402


def _print_message(msg) -> None:
    """把 agent 跑完一轮后产生的新消息打印出来。"""
    if isinstance(msg, AIMessage):
        # AIMessage 的 content 可能是 str 或包含 text/tool_use 的 list
        if isinstance(msg.content, str):
            if msg.content.strip():
                print(f"DJ > {msg.content}")
        else:
            for block in msg.content:
                if isinstance(block, dict) and block.get("type") == "text":
                    text = block.get("text", "")
                    if text.strip():
                        print(f"DJ > {text}")
        # 显示工具调用（让用户看到 DJ 在干活）
        if getattr(msg, "tool_calls", None):
            for tc in msg.tool_calls:
                name = tc.get("name") if isinstance(tc, dict) else getattr(tc, "name", "?")
                args = tc.get("args") if isinstance(tc, dict) else getattr(tc, "args", {})
                print(f"  [调用工具] {name}({args})")
    elif isinstance(msg, ToolMessage):
        # 工具结果太长就截断显示
        content = str(msg.content)
        preview = content if len(content) < 400 else content[:400] + " ..."
        print(f"  [工具返回] {preview}")


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--provider",
        choices=["anthropic", "openai", "google", "zhipu"],
        default=None,
        help="LLM provider，默认读 LLM_PROVIDER 环境变量或回退到 openai (GPT-5.4-mini)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="模型 ID，覆盖默认值（openai=gpt-5.4-mini, zhipu=glm-4-flash）",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="显示工具调用和工具返回（默认开启）",
    )
    args = parser.parse_args()

    print("[正在加载 DJ ...]")
    agent = build_agent(provider=args.provider, model=args.model)

    print("[预热 CLAP 模型 ...]")
    from src.agent.tools import warmup_encoder
    warmup_encoder()

    print("[DJ 已就绪。输入空行退出。]\n")

    config = RunnableConfig(metadata={"thread_id": str(uuid.uuid4())}, tags=["cli"])
    state: dict = {}
    while True:
        try:
            user_input = input("你 > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见。")
            return
        if not user_input:
            print("再见。")
            return

        messages = [*(state.get("messages") or []), HumanMessage(content=user_input)]

        try:
            result = await agent.ainvoke({**state, "messages": messages}, config=config)
        except Exception as e:
            print(f"[错误] {type(e).__name__}: {e}")
            continue

        new_messages = result["messages"][len(messages):]
        for msg in new_messages:
            _print_message(msg)
        print()

        state = result


if __name__ == "__main__":
    try:
        asyncio.run(main())
    finally:
        wait_for_all_tracers()
