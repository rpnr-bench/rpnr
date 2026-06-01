# Architecture Boundaries

This package is the code layer for a GitHub benchmark. For now it keeps only the
pieces needed to configure an LLM endpoint, connect to GitHub MCP, and build a
LangGraph agent.

## Directory Contract

```text
code/rpnr/
  schemas/     Dataclass shapes for configs.
  configs/     Concrete checked-in experiment configs.
  utils/       Small utilities such as `.env` loading.
  mcp/         GitHub MCP binary setup, client wiring, and result formatting.
  agent/       LLM client construction, tool scoping, and agent assembly.
  scripts/     Thin `python -m ...` entry points.
```

Keep this lightweight. Do not add training, SFT, evaluation dashboards, or
provider-specific framework layers before the project actually needs them.

## Rules

`schemas/` contains dataclasses only. It defines object shape, not behavior.

`configs/` contains reproducible runtime choices: model name, API profile, MCP
server transport, and optional local vLLM settings. Task repositories and
allowed tool scopes come from task data. Secrets never go here.

`utils/env.py` resolves secrets and endpoint values from one `AgentConfig` and
`.env`. Entry points load it once and pass the resulting `RuntimeContext` through
the runtime flow explicitly.

`mcp/` is limited to GitHub MCP through the official binary release. Mock tools
for non-GitHub behavior should stay as prompt/task text until real code is
needed.

`agent/` uses LangChain's v1 agent API, backed by LangGraph. It has three
boundaries:

- `llm.py` builds OpenAI-compatible chat clients from runtime config.
- `tools.py` applies task-level MCP tool allowlists and fails on unknown names.
- `factory.py` wires the configured LLM and a caller-provided tool set into the
  benchmark agent.

Notebook code should import the exact modules it uses:

```python
from rpnr.configs.agent_config.local_qwen3_8b_32k import LOCAL_QWEN3_8B_32K
from rpnr.mcp.client import get_mcp_tools
from rpnr.utils.env import load_runtime

runtime = load_runtime(LOCAL_QWEN3_8B_32K, dotenv_path=".env")
tools = await get_mcp_tools(runtime, LOCAL_QWEN3_8B_32K.mcp_server)
```

Agent code should use the factory entry point:

```python
from rpnr.agent import build_agent
from rpnr.configs.agent_config.local_qwen3_8b_32k import LOCAL_QWEN3_8B_32K
from rpnr.mcp.client import get_mcp_tools
from rpnr.utils.env import load_runtime

runtime = load_runtime(LOCAL_QWEN3_8B_32K, dotenv_path=".env")
tools = await get_mcp_tools(runtime, LOCAL_QWEN3_8B_32K.mcp_server)
agent = build_agent(
    runtime,
    config=LOCAL_QWEN3_8B_32K,
    tools=tools,
    allowed_tools={"get_file_contents", "search_code"},
)
```

Local vLLM is just one OpenAI-compatible provider. External APIs such as
DeepSeek are selected by config in the same way.
