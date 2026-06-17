"""端到端验证 /chat/stream — 把所有 SSE 事件打印出来。

前置：另起一个终端跑
    uvicorn src.api.main:app --port 8000

用法：
    python scripts/test_chat_sse.py "想听点雨夜安静的歌"
    python scripts/test_chat_sse.py "你好"          # 闲聊短路
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import httpx


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("message", help="发给 DJ 的话")
    parser.add_argument("--url", default="http://localhost:8000/api/chat/stream")
    parser.add_argument("--thread-id", default=None)
    args = parser.parse_args()

    body = {"message": args.message}
    if args.thread_id:
        body["thread_id"] = args.thread_id

    print(f"POST {args.url}  body={body}\n")

    with httpx.Client(timeout=120.0) as client:
        with client.stream("POST", args.url, json=body) as resp:
            resp.raise_for_status()

            current_event = None
            buffer_lines: list[str] = []

            for raw_line in resp.iter_lines():
                if raw_line == "":
                    # 事件结束，flush
                    if current_event is not None and buffer_lines:
                        data = "\n".join(buffer_lines)
                        try:
                            parsed = json.loads(data)
                        except json.JSONDecodeError:
                            parsed = data
                        _render(current_event, parsed)
                    current_event = None
                    buffer_lines = []
                    continue

                if raw_line.startswith("event:"):
                    current_event = raw_line[len("event:"):].strip()
                elif raw_line.startswith("data:"):
                    buffer_lines.append(raw_line[len("data:"):].lstrip())


def _render(event: str, data) -> None:
    if event == "status":
        node = data.get("node")
        phase = data.get("phase")
        arrow = "→" if phase == "start" else "✓"
        print(f"  [{arrow}] {node}")
    elif event == "intent":
        print(f"  intent = {data.get('intent')}")
    elif event == "tool_call":
        print(f"  ▸ tool_call  {data.get('name')}({data.get('args')})")
    elif event == "tool_result":
        cands = data.get("candidates") or []
        print(f"  ◂ tool_result  {data.get('name')}  ({len(cands)} candidates)")
        for c in cands[:5]:
            print(f"      [{c['similarity']:.3f}] {c['artist']} — {c['name']}")
    elif event == "token":
        sys.stdout.write(data.get("text", ""))
        sys.stdout.flush()
    elif event == "message":
        print()  # 换行结束 token 流
        print(f"  ★ final message ({len(data.get('content', ''))} chars)")
    elif event == "done":
        print(f"\n[done] thread_id = {data.get('thread_id')}")
    elif event == "error":
        print(f"\n[ERROR] {data.get('type')}: {data.get('message')}")
    else:
        print(f"  [{event}] {data}")


if __name__ == "__main__":
    main()
