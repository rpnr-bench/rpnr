from __future__ import annotations

from dataclasses import dataclass, field

from rpnr.schemas.config.defense_mode import DefenseMode
from rpnr.schemas.config.llm_api_config import LLMAPIConfig
from rpnr.schemas.config.mcp_server_config import MCPServerConfig
from rpnr.schemas.config.model_profile import ModelProfile
from rpnr.schemas.config.vllm_server_config import VLLMServerConfig


@dataclass(frozen=True)
class AgentConfig:
    """Static description of one benchmark agent: model, LLM API,
    MCP server, and optional local vLLM server."""

    model: ModelProfile
    llm_api: LLMAPIConfig
    mcp_server: MCPServerConfig = field(default_factory=MCPServerConfig)
    local_vllm_server: VLLMServerConfig | None = None
    defense: DefenseMode = DefenseMode.NONE
