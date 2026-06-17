"""跑一次 chat/stream，只打印 tool_result 事件里的 perception + duration 字段，确认接线。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import httpx


def main() -> None:
    body = {"message": "想听点温暖的民谣"}
    with httpx.Client(timeout=120.0) as client:
        with client.stream("POST", "http://localhost:8000/api/chat/stream", json=body) as resp:
            resp.raise_for_status()
            current_event = None
            buf: list[str] = []
            for line in resp.iter_lines():
                if line == "":
                    if current_event == "tool_result" and buf:
                        payload = json.loads("\n".join(buf))
                        print(f"tool: {payload.get('name')}")
                        for c in payload.get("candidates", [])[:5]:
                            p = c.get("perception")
                            dur_ms = c.get("duration_ms")
                            dur_str = f"{dur_ms // 1000}s" if dur_ms else "?"
                            if p:
                                print(
                                    f"  [{dur_str:>4s}]  {c['artist']} — {c['name']}"
                                    f"  W={p['warmth']:.2f}  D={p['density']:.2f}  "
                                    f"T={p['tension']:.2f}  B={p['brightness']:.2f}"
                                )
                            else:
                                print(f"  [{dur_str:>4s}]  {c['artist']} — {c['name']}  (no perception)")
                    current_event = None
                    buf = []
                    continue
                if line.startswith("event:"):
                    current_event = line[6:].strip()
                elif line.startswith("data:"):
                    buf.append(line[5:].lstrip())


if __name__ == "__main__":
    main()
