"""LLM provider 工厂 — 在 Anthropic / OpenAI / Google 间切换，对上层透明。

LangChain 的 BaseChatModel 统一了 .invoke / .stream / .bind_tools 接口，
所以 agent 代码完全 provider-agnostic。切换 provider 只需改环境变量或参数。
"""

from __future__ import annotations

import os
from typing import Literal

from langchain_core.language_models.chat_models import BaseChatModel

Provider = Literal["anthropic", "openai", "google"]

DEFAULT_MODELS: dict[str, str] = {
    "anthropic": "claude-sonnet-4-6",
    "openai": "gpt-5.4-mini",
    "google": "gemini-2.5-flash",
}


def get_llm(
    provider: Provider | None = None,
    model: str | None = None,
    temperature: float = 0.7,
) -> BaseChatModel:
    """根据 provider 返回 chat model。

    优先级：参数 > LLM_PROVIDER 环境变量 > 'google'（Phase 4.1 默认 Gemini）。
    """
    resolved_provider = provider or os.environ.get("LLM_PROVIDER", "google")
    if resolved_provider not in DEFAULT_MODELS:
        raise ValueError(f"未知 provider: {resolved_provider!r}，支持 {list(DEFAULT_MODELS)}")

    resolved_model = model or DEFAULT_MODELS[resolved_provider]

    if resolved_provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(
            model=resolved_model,
            temperature=temperature,
        )

    if resolved_provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=resolved_model,
            temperature=temperature,
        )

    # google / gemini
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=resolved_model,
        temperature=temperature,
    )
