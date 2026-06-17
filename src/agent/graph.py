"""MoodDJ Agent 主状态图。

显式 StateGraph（不是 prebuilt create_react_agent），多节点 + 条件边。

```
START
  ↓
intent_router
  ↓
[intent == "chat"?]
  ├── yes ─────────────────────────────────────────┐
  ↓                                                │
context_enricher                                   │
  ↓                                                │
planner ◄────────────────────────────┐             │
  ↓                                  │             │
[has tool_calls?]                    │             │
  ├── yes → executor (HITL)          │             │
  │           ↓                      │             │
  │         reflector                │             │
  │           ↓                      │             │
  │      [action]                    │             │
  │       ├── retry ─────────────────┘             │
  │       └── ok / cap ───────────────────┐        │
  └── no ───────────────────────────────► responder ◄┘
                                              ↓
                                             END
```

Phase 4.2b 主要变化:
- executor 内置 HITL interrupt（拦截 destructive tools）
- 新增 reflector 节点 + retry 边
- compile 时挂 PostgresSaver checkpointer（interrupt 必须）
"""

from __future__ import annotations

from langchain_core.messages import AIMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from src.agent.llm import Provider
from src.agent.nodes.context_enricher import context_enricher
from src.agent.nodes.executor import executor
from src.agent.nodes.intent_router import make_intent_router
from src.agent.nodes.planner import make_planner
from src.agent.nodes.reflector import make_reflector
from src.agent.nodes.responder import make_responder
from src.agent.state import DJState


def _route_after_intent(state: DJState) -> str:
    """intent_router 之后：闲聊直接到 responder，其余走 enricher → planner 链。"""
    return "responder" if state.get("intent") == "chat" else "context_enricher"


def _route_after_planner(state: DJState) -> str:
    """planner 之后：还有 tool_calls 就执行，否则进 responder 收尾。"""
    last = state["messages"][-1] if state.get("messages") else None
    if isinstance(last, AIMessage) and getattr(last, "tool_calls", None):
        return "executor"
    return "responder"


def _route_after_reflector(state: DJState) -> str:
    """reflector 之后：retry → planner 重跑；ok / cap → responder 收尾。"""
    return "planner" if state.get("reflection_action") == "retry" else "responder"


def build_agent(
    provider: Provider | None = None,
    model: str | None = None,
    responder_provider: Provider | None = None,
    responder_model: str | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
) -> CompiledStateGraph:
    """构造编译后的 LangGraph agent。

    Args:
        provider: planner / intent_router / reflector 用的 provider
        model: 同上模型 ID
        responder_provider: responder 可以独立选 provider
        responder_model: 同上
        checkpointer: LangGraph checkpointer 实例（PostgresSaver / MemorySaver）。
                      interrupt() 必须依赖 checkpointer 才能工作。
    """
    intent_router = make_intent_router(provider=provider)
    planner = make_planner(provider=provider, model=model)
    reflector = make_reflector(provider=provider, model=model)
    responder = make_responder(
        provider=responder_provider or provider,
        model=responder_model or model,
    )

    graph = StateGraph(DJState)

    graph.add_node("intent_router", intent_router)
    graph.add_node("context_enricher", context_enricher)
    graph.add_node("planner", planner)
    graph.add_node("executor", executor)
    graph.add_node("reflector", reflector)
    graph.add_node("responder", responder)

    graph.add_edge(START, "intent_router")
    graph.add_conditional_edges(
        "intent_router",
        _route_after_intent,
        {"responder": "responder", "context_enricher": "context_enricher"},
    )
    graph.add_edge("context_enricher", "planner")
    graph.add_conditional_edges(
        "planner",
        _route_after_planner,
        {"executor": "executor", "responder": "responder"},
    )
    graph.add_edge("executor", "reflector")
    graph.add_conditional_edges(
        "reflector",
        _route_after_reflector,
        {"planner": "planner", "responder": "responder"},
    )
    graph.add_edge("responder", END)

    return graph.compile(checkpointer=checkpointer)
