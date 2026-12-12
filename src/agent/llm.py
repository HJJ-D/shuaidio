"""LLM provider 工厂 — 在 OpenAI / 智谱 / Anthropic / Google 间切换，对上层透明。

LangChain 的 BaseChatModel 统一了 .invoke / .stream / .bind_tools 接口，
所以 agent 代码完全 provider-agnostic。切换 provider 只需改环境变量或参数。
"""

from __future__ import annotations

import asyncio
import os
from itertools import count
from typing import Any, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk

from src.retry import call_with_retry, retry_delay

Provider = Literal["anthropic", "openai", "google", "zhipu"]

DEFAULT_PROVIDER: Provider = "openai"

DEFAULT_MODELS: dict[str, str] = {
    "anthropic": "claude-sonnet-4-6",
    "openai": "gpt-5.4-mini",
    "google": "gemini-2.5-flash",
    "zhipu": "glm-4-flash",
}

DEFAULT_ZHIPUAI_BASE_URL = "https://open.bigmodel.cn/api/paas/v4/"
_ONLINE_REQUEST_TIMEOUT = 15.0


def resolve_provider(provider: Provider | None = None) -> Provider:
    """Resolve and validate the configured provider in one place."""
    resolved = provider or os.environ.get("LLM_PROVIDER", DEFAULT_PROVIDER)
    if resolved not in DEFAULT_MODELS:
        raise ValueError(f"未知 provider: {resolved!r}，支持 {list(DEFAULT_MODELS)}")
    return resolved  # type: ignore[return-value]


def get_llm(
    provider: Provider | None = None,
    model: str | None = None,
    temperature: float = 0.7,
    *,
    managed_retries: bool = False,
) -> BaseChatModel:
    """根据 provider 返回 chat model。

    优先级：参数 > LLM_PROVIDER 环境变量 > 'openai'。
    """
    resolved_provider = resolve_provider(provider)

    resolved_model = model or DEFAULT_MODELS[resolved_provider]
    # 在线调用由 invoke_llm / stream_llm 统一退避，关闭 SDK 内层重试。
    options = {"timeout": _ONLINE_REQUEST_TIMEOUT, "max_retries": 0} if managed_retries else {}

    if resolved_provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(
            model=resolved_model,
            temperature=temperature,
            **options,
        )

    if resolved_provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=resolved_model,
            temperature=temperature,
            **options,
        )

    if resolved_provider == "zhipu":
        # 智谱开放平台兼容 OpenAI Chat Completions。使用独立 key，避免在未配置
        # ZHIPUAI_API_KEY 时意外把 OPENAI_API_KEY 发往第三方 endpoint。
        api_key = os.environ.get("ZHIPUAI_API_KEY")
        if not api_key:
            raise ValueError("使用 zhipu provider 时必须设置 ZHIPUAI_API_KEY")

        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=resolved_model,
            temperature=temperature,
            api_key=api_key,
            base_url=os.environ.get("ZHIPUAI_BASE_URL", DEFAULT_ZHIPUAI_BASE_URL),
            **options,
        )

    # google / gemini
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=resolved_model,
        temperature=temperature,
        **options,
    )


def invoke_llm(runnable: Any, messages: list, *, operation: str) -> Any:
    """执行在线 LLM 调用，适用于结构化输出和工具规划。"""
    return call_with_retry(operation, lambda: runnable.invoke(messages))


async def stream_llm(llm: BaseChatModel, messages: list, *, operation: str) -> AIMessage:
    """保留 LangGraph 的流式回调，只在用户可见文本出现之前重试。"""
    for attempt in count(1):
        aggregate: AIMessageChunk | None = None
        try:
            async for chunk in llm.astream(messages):
                aggregate = chunk if aggregate is None else aggregate + chunk
            return aggregate if aggregate is not None else AIMessage(content="")
        except Exception as error:
            if aggregate is not None and aggregate.text:
                raise
            delay = retry_delay(error, attempt, operation)
            if delay is None:
                raise
            await asyncio.sleep(delay)


def get_structured_llm(
    llm: BaseChatModel,
    schema: type[Any],
    provider: Provider | None = None,
) -> Any:
    """Return a schema-bound model using a provider-compatible strategy.

    GLM's OpenAI-compatible endpoint may emit ordinary YAML when asked for the
    default JSON structured-output mode. Its Function Calling mode returns a
    stable tool-call payload that LangChain can parse into the Pydantic schema.
    """
    if resolve_provider(provider) == "zhipu":
        return llm.with_structured_output(schema, method="function_calling")
    return llm.with_structured_output(schema)
