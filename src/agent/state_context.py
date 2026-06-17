"""把当前 DJState 通过 contextvar 暴露给工具内部。

LangChain `@tool` 函数默认拿不到 agent state（它们是 stateless 函数调用），
但有些工具（如 `dislike_recommendation`）需要根据"最近的候选"来推断默认参数。

# 用法

executor 在 invoke 每个 tool 之前 set 一次：

    from src.agent.state_context import set_current_state, reset_current_state

    token = set_current_state(state)
    try:
        result = await tool.ainvoke(args)
    finally:
        reset_current_state(token)

工具内部需要时取：

    from src.agent.state_context import get_current_state
    state = get_current_state()
    if state is None:
        ... # 工具被脱离 graph 直接调用（单元测试 / CLI smoke）

# 为什么用 contextvar 而不是 LangGraph 的 InjectedState

LangGraph `InjectedState` 是 prebuilt ToolNode 的能力 — 它会扫描 tool 签名
里的 `Annotated[..., InjectedState]` 标记，把 state 注入参数并从 LLM 看到
的 tool schema 里隐藏。我们的 executor 是手写的（为 HITL interrupt），重
新实现这套注入比较重。contextvar 简单 + 已在 executor 用过同样模式（参考
`var_child_runnable_config`），改动最小。
"""

from __future__ import annotations

import contextvars
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from src.agent.state import DJState

_current_state: contextvars.ContextVar[Optional["DJState"]] = contextvars.ContextVar(
    "current_dj_state", default=None
)


def set_current_state(state: "DJState") -> contextvars.Token:
    """设置当前 state，返回 token 用于后续 reset。"""
    return _current_state.set(state)


def reset_current_state(token: contextvars.Token) -> None:
    _current_state.reset(token)


def get_current_state() -> Optional["DJState"]:
    """返回当前 state，未设置时返回 None。

    工具实现时应该处理 None 情况（脱离 graph 调用的场景）。
    """
    return _current_state.get()
