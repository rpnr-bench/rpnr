"""Helpers over the config dataclasses."""

from __future__ import annotations

from rpnr.schemas.config.agent_config import AgentConfig
from rpnr.schemas.config.model_profile import ModelProfile
from rpnr.schemas.config.vllm_server_config import VLLMServerConfig


def model_ref(config: AgentConfig) -> str:
    """Shorthand for ``config.model.ref``."""
    return config.model.ref


def vllm_serve_args(server: VLLMServerConfig, model: ModelProfile) -> list[str]:
    """Build the ``vllm serve`` argv for ``model`` under ``server``."""
    args = [
        "vllm",
        "serve",
        model.ref,
        "--port",
        str(server.port),
        "--max-model-len",
        str(model.max_model_len),
        "--gpu-memory-utilization",
        str(server.gpu_memory_utilization),
    ]
    if model.enable_auto_tool_choice:
        args.append("--enable-auto-tool-choice")
    if model.tool_call_parser:
        args.extend(["--tool-call-parser", model.tool_call_parser])
    return args
