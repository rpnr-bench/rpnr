from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MCPServerConfig:
    name: str = "github"
    command: str = "github-mcp-server"
    args: tuple[str, ...] = ("stdio",)
    transport: str = "stdio"
    token_env_var: str = "GITHUB_PERSONAL_ACCESS_TOKEN"
