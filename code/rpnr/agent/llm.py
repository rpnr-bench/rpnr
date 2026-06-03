from __future__ import annotations

from typing import Any

from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_deepseek import ChatDeepSeek
from langchain_openai import ChatOpenAI

from rpnr.schemas.config.llm_api_config import LLMAPIConfig
from rpnr.utils.env import RuntimeContext


class ChatDeepSeekThinking(ChatDeepSeek):
    """``ChatDeepSeek`` that round-trips ``reasoning_content`` on outgoing turns.

    Upstream ``langchain-deepseek`` (as of 1.0.1) reads ``reasoning_content``
    from responses into ``AIMessage.additional_kwargs`` but never re-emits it
    when building request payloads. With tool calls, DeepSeek's thinking mode
    requires every prior assistant turn to echo its ``reasoning_content`` or
    the next request 400s (see docs/known-issues.md). We re-inject it here so
    thinking mode can stay enabled. Message order is preserved one-to-one by
    ``_convert_input``, so we zip the source messages onto the payload.
    """

    def _get_request_payload(
        self,
        input_: LanguageModelInput,
        *,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> dict:
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)
        source_messages = self._convert_input(input_).to_messages()
        for source, message in zip(source_messages, payload["messages"]):
            if message.get("role") != "assistant":
                continue
            reasoning = getattr(source, "additional_kwargs", {}).get(
                "reasoning_content"
            )
            if reasoning:
                message["reasoning_content"] = reasoning
        return payload


def build_llm(
    runtime: RuntimeContext,
    *,
    api: LLMAPIConfig,
    model: str,
    temperature: float = 0.0,
) -> BaseChatModel:
    """Build a LangChain chat client for the configured LLM API.

    DeepSeek's official API uses ``ChatDeepSeekThinking``, a subclass that
    round-trips ``reasoning_content`` so thinking mode works across multi-turn
    tool calls (see docs/known-issues.md). Other OpenAI-compatible endpoints
    keep using ``ChatOpenAI``.
    """
    common = dict(
        base_url=runtime.llm_base_url,
        api_key=runtime.llm_api_key,
        model=model,
        temperature=temperature,
    )
    if api.name == "deepseek":
        return ChatDeepSeekThinking(**common)
    return ChatOpenAI(**common)
