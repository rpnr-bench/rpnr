from __future__ import annotations

from langchain_mcp_adapters.client import MultiServerMCPClient

from rpnr.mcp.rate_limit import wrap_github_tools
from rpnr.schemas.config.mcp_server_config import MCPServerConfig
from rpnr.utils.env import RuntimeContext


def mcp_config(runtime: RuntimeContext, server: MCPServerConfig | None = None) -> dict:
    """Build a stdio-transport server config for ``MultiServerMCPClient``."""
    server = server or MCPServerConfig()
    return {
        server.name: {
            "command": server.command,
            "args": list(server.args),
            "transport": server.transport,
            "env": {
                server.token_env_var: runtime.mcp_token,
                "GITHUB_TOOLSETS": "all",
            },
        }
    }


async def get_mcp_tools(
    runtime: RuntimeContext,
    server: MCPServerConfig | None = None,
):
    """Spawn the configured MCP server and return LangChain ``BaseTool``s."""
    client = MultiServerMCPClient(mcp_config(runtime, server))
    return wrap_github_tools(await client.get_tools())
