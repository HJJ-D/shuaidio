"""会话级画像 session_context —— 累积 + 压缩"这一会儿用户在听什么、什么调性"。

与 pending_request（覆盖式指代指针）**分层**：
- pending_request：每轮覆盖，回答"当前省略句指向谁"。
- session_context：**累积不覆盖**，承载会话画像；喂 planner / responder 用来"懂你"。
  对应 docs/memory_system.md 的「中期记忆」。

设计取舍（CLAUDE.md 原则 1：不过度工程化）：
- 累积用**确定性 FIFO 上限**做压缩（capping），不在每轮调 LLM——保持
  context_enricher "纯 Python、便宜" 的定位。真正的 LLM 滚动摘要留作后续升级。
- artist / vibe 各保留最近 _CAP 个（去重相邻重复）。

详见 docs/conversation_context.md §2.D。
"""

from __future__ import annotations

from typing import Optional

# 最近 artist / vibe 各保留多少个（超出即 FIFO 丢弃 = 压缩）
_CAP = 8


def update_session_context(
    prev: Optional[dict],
    pending: Optional[dict],
) -> dict:
    """读上一轮 session_context + 本轮 pending_request，累积出新的 session_context。

    由 context_enricher 在 intent_router 之后调用（此时 pending_request 已写好）。
    纯函数，不改入参。
    """
    sc = dict(prev or {})
    artists: list[str] = list(sc.get("artists") or [])
    vibes: list[str] = list(sc.get("vibes") or [])

    if pending:
        artist = (pending.get("artist") or "").strip()
        if artist and (not artists or artists[-1] != artist):
            artists.append(artist)
        vibe = (pending.get("vibe") or "").strip()
        if vibe and (not vibes or vibes[-1] != vibe):
            vibes.append(vibe)

    sc["artists"] = artists[-_CAP:]
    sc["vibes"] = vibes[-_CAP:]
    sc["turns"] = int(sc.get("turns") or 0) + 1
    return sc


def format_session_context(sc: Optional[dict]) -> str:
    """把 session_context 压成一行人话，供 planner / responder 注入系统提示。

    空 / 信息不足时返回 ""（调用方自然降级为不注入）。
    """
    if not sc:
        return ""
    parts: list[str] = []
    artists = [a for a in (sc.get("artists") or []) if a]
    vibes = [v for v in (sc.get("vibes") or []) if v]
    if artists:
        parts.append("聊到过的艺人：" + "、".join(artists))
    if vibes:
        parts.append("提过的感觉：" + "、".join(vibes))
    return "；".join(parts)
