# Starting the Agent

Use `build_agent` with a checked-in config and a tool set from MCP. The config
supplies the model and API profile. Pass task-derived tool names when the agent
should be restricted to the task's allowed MCP scope.

```python
import asyncio

from rpnr.agent import build_agent
from rpnr.configs.agent_config.official_deepseek_v4_flash import OFFICIAL_DEEPSEEK_V4_FLASH
from rpnr.mcp.client import get_mcp_tools
from rpnr.utils.env import load_runtime


async def main():
    runtime = load_runtime(OFFICIAL_DEEPSEEK_V4_FLASH, dotenv_path=".env")
    tools = await get_mcp_tools(runtime, OFFICIAL_DEEPSEEK_V4_FLASH.mcp_server)
    allowed_tools = {"get_file_contents", "search_code"}
    agent = build_agent(
        runtime,
        config=OFFICIAL_DEEPSEEK_V4_FLASH,
        tools=tools,
        allowed_tools=allowed_tools,
    )
    result = await agent.ainvoke(
        {"messages": [{"role": "user", "content": "List the configured repository branches."}]}
    )
    print(result["messages"][-1].content)


asyncio.run(main())
```

For local vLLM, switch the import and pass `LOCAL_QWEN3_8B_32K` to
`build_agent`:

```python
from rpnr.configs.agent_config.local_qwen3_8b_32k import LOCAL_QWEN3_8B_32K
```

For DeepSeek V4 Pro, switch the import and pass `OFFICIAL_DEEPSEEK_V4_PRO` to
`build_agent`:

```python
from rpnr.configs.agent_config.official_deepseek_v4_pro import OFFICIAL_DEEPSEEK_V4_PRO
```
