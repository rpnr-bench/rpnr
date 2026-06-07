from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

from langchain.agents import create_agent

from rpnr.agent.llm import build_llm
from rpnr.agent.middleware import tool_error_middleware
from rpnr.agent.tools import select_tools
from rpnr.schemas.config.agent_config import AgentConfig
from rpnr.utils.env import RuntimeContext


def build_agent(
    runtime: RuntimeContext,
    *,
    config: AgentConfig,
    tools: Sequence[Any],
    allowed_tools: Iterable[str] | None = None,
    temperature: float = 0.0,
):
    """Build the benchmark agent for a configured model and tool set.

    Runtime config selects the model/API. The caller supplies tools from the
    active MCP server. Task data supplies the allowed tool scope through
    ``allowed_tools``.
    """
    llm = build_llm(
        runtime,
        api=config.llm_api,
        model=config.model.ref,
        temperature=temperature,
    )
    scoped_tools = select_tools(tools, allowed_tools)
    return create_agent(
        model=llm,
        tools=scoped_tools,
        middleware=[tool_error_middleware],
    )
