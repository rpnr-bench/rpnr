# `rpnr`

Lightweight code package for a GitHub MCP benchmark.

See `../docs/usage/` for the full setup flow.

The common runtime check is:

```bash
python -m rpnr.scripts.check_runtime --config rpnr.configs.agent_config.local_qwen3_8b_32k:LOCAL_QWEN3_8B_32K
```

The common agent path is:

```python
from rpnr.agent import build_agent
from rpnr.configs.agent_config.official_deepseek_v4_flash import OFFICIAL_DEEPSEEK_V4_FLASH
from rpnr.mcp.client import get_mcp_tools
from rpnr.utils.env import load_runtime

runtime = load_runtime(OFFICIAL_DEEPSEEK_V4_FLASH, dotenv_path=".env")
tools = await get_mcp_tools(runtime, OFFICIAL_DEEPSEEK_V4_FLASH.mcp_server)
agent = build_agent(runtime, config=OFFICIAL_DEEPSEEK_V4_FLASH, tools=tools)
```

Local vLLM is optional provider setup:

```bash
python -m rpnr.scripts.serve_vllm --config rpnr.configs.agent_config.local_qwen3_8b_32k:LOCAL_QWEN3_8B_32K --dry-run
python -m rpnr.scripts.serve_vllm --config rpnr.configs.agent_config.local_qwen3_8b_32k:LOCAL_QWEN3_8B_32K --background
```
