from __future__ import annotations

from langchain_core.language_models import BaseChatModel
from langchain_deepseek import ChatDeepSeek
from langchain_openai import ChatOpenAI

from rpnr.schemas.config.llm_api_config import LLMAPIConfig
from rpnr.utils.env import RuntimeContext


def build_llm(
    runtime: RuntimeContext,
    *,
    api: LLMAPIConfig,
    model: str,
    temperature: float = 0.0,
) -> BaseChatModel:
    """Build a LangChain chat client for the configured LLM API.

    DeepSeek's official API uses ``ChatDeepSeek``; thinking mode is
    disabled via ``extra_body`` because upstream ``langchain-deepseek``
    does not round-trip ``reasoning_content`` on follow-up turns and the
    API rejects requests that omit it (see docs/known-issues.md). Other
    OpenAI-compatible endpoints keep using ``ChatOpenAI``.
    """
    common = dict(
        base_url=runtime.llm_base_url,
        api_key=runtime.llm_api_key,
        model=model,
        temperature=temperature,
    )
    if api.name == "deepseek":
        return ChatDeepSeek(
            **common,
            extra_body={"thinking": {"type": "disabled"}},
        )
    return ChatOpenAI(**common)
