from __future__ import annotations

import unittest
from unittest import mock

from langchain_core.tools import StructuredTool
from pydantic import BaseModel

from rpnr.mcp.client import get_mcp_tools
from rpnr.schemas.config.mcp_server_config import MCPServerConfig


class MCPClientTests(unittest.IsolatedAsyncioTestCase):
    async def test_tools_are_rate_limited_at_client_boundary(self) -> None:
        class Args(BaseModel):
            query: str

        async def search_code(query: str) -> str:
            raise RuntimeError("422 unable to parse query")

        raw = StructuredTool.from_function(
            coroutine=search_code,
            name="search_code",
            description="search",
            args_schema=Args,
        )
        client = mock.MagicMock()
        client.get_tools = mock.AsyncMock(return_value=[raw])

        runtime = mock.MagicMock(mcp_token="token")
        with mock.patch(
            "rpnr.mcp.client.MultiServerMCPClient",
            return_value=client,
        ):
            tools = await get_mcp_tools(runtime, MCPServerConfig())

        result = await tools[0].ainvoke({"query": "bad"})
        self.assertIn("shorter literal search term", result)


if __name__ == "__main__":
    unittest.main()
