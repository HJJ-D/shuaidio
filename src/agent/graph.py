"""MoodDJ Agent 主状态图。

```
START ─┬─ intent_router ─────┐
       └─ context_enricher ──┴─ long_term_memory_capture
                                  ├─ chat → responder → END
                                  └─ planner ─┬─ 无工具 → responder
                                              └─ executor (HITL) → reflector
                                                                     ├─ retry → planner
                                                                     └─ ok / cap → responder
```
"""

from __future__ import annotations

import asyncio
import sys
from collections.abc import Awaitable, Callable
from inspect import iscoroutinefunction

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.runnables.config import set_config_context
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from src.agent.llm import Provider
from src.agent.nodes.context_enricher import context_enricher
from src.agent.nodes.executor import executor
from src.agent.nodes.intent_router import make_intent_router
from src.agent.nodes.long_term_memory import long_term_memory_capture
from src.agent.nodes.planner import make_planner
from src.agent.nodes.reflector import make_reflector
from src.agent.nodes.responder import make_responder
from src.agent.state import DJState


def _route_after_context(state: DJState) -> str:
    """意图与上下文就绪后，闲聊直接回复，其余交给 Planner。"""
    if state.get("intent") == "chat" and state.get("forced_tool") != "deep_discover":
        return "responder"
    return "planner"


def _route_after_planner(state: DJState) -> str:
    """planner 之后：还有 tool_calls 就执行，否则进 responder 收尾。"""
    last = state["messages"][-1] if state.get("messages") else None
    if isinstance(last, AIMessage) and getattr(last, "tool_calls", None):
        return "executor"
    return "responder"


def _route_after_reflector(state: DJState) -> str:
    """reflector 之后：retry → planner 重跑；ok / cap → responder 收尾。"""
    return "planner" if state.get("reflection_action") == "retry" else "responder"


def _with_node_config(node: Callable[[DJState], dict | Awaitable[dict]]) -> Callable:
    """在 Python 3.10 的异步图执行中把节点回调传给内部模型。"""
    if sys.version_info >= (3, 11):
        return node

    if iscoroutinefunction(node):

        async def async_node(state: DJState, *, config: RunnableConfig) -> dict:
            with set_config_context(config) as context:
                return await context.run(asyncio.create_task, node(state))

        return async_node

    def sync_node(state: DJState, *, config: RunnableConfig) -> dict:
        with set_config_context(config) as context:
            return context.run(node, state)

    return sync_node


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

    graph.add_node("intent_router", _with_node_config(intent_router))
    graph.add_node("long_term_memory_capture", long_term_memory_capture)
    graph.add_node("context_enricher", context_enricher)
    graph.add_node("planner", _with_node_config(planner))
    graph.add_node("executor", executor)
    graph.add_node("reflector", _with_node_config(reflector))
    graph.add_node("responder", _with_node_config(responder))

    graph.add_edge(START, "intent_router")
    graph.add_edge(START, "context_enricher")
    graph.add_edge(["intent_router", "context_enricher"], "long_term_memory_capture")
    graph.add_conditional_edges(
        "long_term_memory_capture",
        _route_after_context,
        {"responder": "responder", "planner": "planner"},
    )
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

    return graph.compile(checkpointer=checkpointer, name="MoodDJ")
