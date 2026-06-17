"""推荐过滤集合的统一构建器。

search_by_vibe / recommend_like 内部调用 build_exclusion_set() 拿到
"本轮不要再推这些 track_id"的集合，三个来源合并：

1. session_played_ids        — 本 thread 已播放过（state-backed）
2. session_recommended_ids   — 本 thread 已展示候选过（state-backed）
3. recent_skipped_ids        — 近 24h 早跳的（view-backed，跨 thread 生效）

详见 docs/memory_system.md §3 + §6（早跳的动态权重 / 冷却双通路）。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from src.services.memory.cooldown import get_recent_skipped_ids

if TYPE_CHECKING:
    from src.agent.state import DJState


def build_exclusion_set(state: Optional["DJState"] = None) -> frozenset[str]:
    """返回当前 agent 调用应过滤掉的 track_id 集合。

    Args:
        state: 显式传入 DJState；不传则从 state_context contextvar 读
               （工具内常规调用路径）。

    Returns:
        frozenset 是 hashable 的，调用方可直接放到 SQL 参数（先 list()）或
        做 set 运算。空集合时 SQL 的 `!= ALL(%s)` 仍能正常工作。
    """
    if state is None:
        # 延迟导入避免 src/services/memory ↔ src/agent 循环
        from src.agent.state_context import get_current_state

        state = get_current_state()

    exc: set[str] = set()
    if state is not None:
        exc.update(state.get("session_played_ids") or [])
        exc.update(state.get("session_recommended_ids") or [])
    exc.update(get_recent_skipped_ids())
    exc.discard("")  # 防御性 — 万一上游写入空字符串
    return frozenset(exc)
