from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from rpnr.schemas.config.agent_config import AgentConfig


def _ensure_local_bin_on_path() -> None:
    """Prepend the repo-local ``.bin/`` (populated by scripts/install-github-mcp.sh)
    to ``PATH`` so subprocesses like ``github-mcp-server`` resolve in notebooks
    whose kernel was launched without the user's shell PATH tweaks."""
    # env.py lives at <repo>/code/rpnr/utils/env.py → repo root is parents[3].
    bin_dir = Path(__file__).resolve().parents[3] / ".bin"
    if not bin_dir.is_dir():
        return
    bin_str = str(bin_dir)
    parts = [p for p in os.environ.get("PATH", "").split(os.pathsep) if p]
    if bin_str in parts:
        return
    os.environ["PATH"] = os.pathsep.join([bin_str, *parts])


@dataclass(frozen=True)
class RuntimeContext:
    """Runtime values resolved once from config and process environment."""

    mcp_token: str
    llm_base_url: str
    llm_api_key: str


def _required_env(name: str, *, purpose: str) -> str:
    value = os.environ.get(name)
    if value:
        return value
    if value is None:
        raise RuntimeError(f"{name} is required for {purpose}.")
    raise RuntimeError(f"{name} is empty for {purpose}.")


def load_runtime(config: AgentConfig, *, dotenv_path: str | None = None) -> RuntimeContext:
    """Resolve all runtime secrets and endpoint values for one agent config."""
    try:
        from dotenv import load_dotenv
    except ModuleNotFoundError:
        if dotenv_path is not None:
            raise RuntimeError("python-dotenv is required to load settings from a .env file.") from None
    else:
        load_dotenv(dotenv_path=dotenv_path, override=False)

    _ensure_local_bin_on_path()

    api = config.llm_api
    api_key = os.environ.get(api.api_key_env_var)
    if not api_key:
        if api.default_api_key is None:
            api_key = _required_env(api.api_key_env_var, purpose=f"LLM API '{api.name}'")
        else:
            api_key = api.default_api_key

    return RuntimeContext(
        mcp_token=_required_env(
            config.mcp_server.token_env_var,
            purpose=f"MCP server '{config.mcp_server.name}'",
        ),
        llm_base_url=api.base_url,
        llm_api_key=api_key,
    )
