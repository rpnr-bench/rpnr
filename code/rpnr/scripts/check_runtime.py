from __future__ import annotations

import argparse
import asyncio

from rpnr.configs.loader import load_config
from rpnr.mcp.status_check import check_mcp_server
from rpnr.utils.formatter import format_for_display
from rpnr.utils.env import load_runtime


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run lightweight RPNR benchmark checks.")
    parser.add_argument(
        "--config",
        default="rpnr.configs.agent_config.local_qwen3_8b_32k:LOCAL_QWEN3_8B_32K",
        help=(
            "Python agent config path, e.g. "
            "rpnr.configs.agent_config.local_qwen3_8b_32k:LOCAL_QWEN3_8B_32K"
        ),
    )
    parser.add_argument("--dotenv-path", default=".env", help="Path to the runtime .env file.")
    return parser.parse_args()


async def main() -> None:
    args = parse_args()
    from rpnr.mcp.client import get_mcp_tools

    config = load_config(args.config)
    runtime = load_runtime(config, dotenv_path=args.dotenv_path)

    print(format_for_display({
        "model": config.model.ref,
        "llm_api": {
            "name": config.llm_api.name,
            "base_url": runtime.llm_base_url,
            "api_key_env_var": config.llm_api.api_key_env_var,
            "api_key_set": bool(runtime.llm_api_key),
        },
        "mcp_token_env_var": config.mcp_server.token_env_var,
        "mcp_token_set": bool(runtime.mcp_token),
    }))
    print(format_for_display(check_mcp_server(config.mcp_server)))
    tools = await get_mcp_tools(runtime, config.mcp_server)
    print(format_for_display({"tool_count": len(tools), "sample": [tool.name for tool in tools[:10]]}))


if __name__ == "__main__":
    asyncio.run(main())
