from __future__ import annotations

import shutil
from typing import Any

from rpnr.schemas.config.mcp_server_config import MCPServerConfig


def check_mcp_server(server: MCPServerConfig | None = None) -> dict[str, Any]:
    server = server or MCPServerConfig()
    path = shutil.which(server.command)
    if path is not None:
        return {"status": "present", "command": server.command, "path": path}

    raise RuntimeError(f"Configured MCP command is not on PATH: {server.command}")


__all__ = ["check_mcp_server"]
