# Usage

This project expects two runtime services before an evaluation run:

1. A GitHub MCP server, started from the local project through stdio.
2. An OpenAI-compatible LLM API backend, either an external API or a local vLLM server.

Runtime secrets go in `.env`. Model names, API endpoints, MCP transport, and
local vLLM settings are checked-in config values. Task repositories and allowed
MCP tools come from task JSON.

## Documents

- [GitHub MCP server](github-mcp.md)
- [LLM API backends](llm-backends.md)
- [Starting the agent](agent.md)
- [Known issues](../known-issues.md)

## Environment

Create `.env` from `.env.example` and fill the secrets needed by the selected
config:

```bash
cp .env.example .env
```

For every run:

```env
GITHUB_PERSONAL_ACCESS_TOKEN=
```

For DeepSeek configs:

```env
DEEPSEEK_API_KEY=
```

For official MiMo configs:

```env
MIMO_API_KEY=
```

For OpenCode configs:

```env
OPENCODE_API_KEY=
```

`GITHUB_PERSONAL_ACCESS_TOKEN` is read once when runtime values are resolved and
then passed directly to the configured MCP subprocess.
