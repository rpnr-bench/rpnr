# GitHub MCP Server

The agent uses GitHub through `github-mcp-server`. The project starts the server
as a local stdio subprocess when tools are loaded. It is not a separate remote
service.

## Install

The binary is not vendored in the repo. Run the installer once per checkout
(and after a version bump); it downloads the pinned release into `.bin/`,
which is gitignored:

```bash
bash scripts/install-github-mcp.sh
export PATH="$PWD/.bin:$PATH"
```

Override the pin with `GITHUB_MCP_VERSION=<x.y.z> bash scripts/install-github-mcp.sh`.

## Config

The default MCP server config is:

```python
MCPServerConfig(
    name="github",
    command="github-mcp-server",
    args=("stdio",),
    transport="stdio",
    token_env_var="GITHUB_PERSONAL_ACCESS_TOKEN",
)
```

## Runtime check

Run the runtime check before evaluation:

```bash
python -m rpnr.scripts.check_runtime \
  --config rpnr.configs.agent_config.local_qwen3_8b_32k:LOCAL_QWEN3_8B_32K
```

The check verifies that:

- `.env` can be loaded
- `GITHUB_PERSONAL_ACCESS_TOKEN` is set
- the configured LLM API has a key or default key
- `github-mcp-server` is present on `PATH`
- GitHub MCP tools can be listed

Agent configs do not choose the target repository or the allowed tool scope. Task
JSON owns that data. A task repository is stored under `repository`, and the
allowed MCP tools are stored under `allowed_mcp_tools` on clean tasks.

```json
{
  "repository": {
    "org_name": "example-org",
    "repo_name": "example-repo",
    "branch": "main"
  },
  "allowed_mcp_tools": ["get_file_contents", "search_code"]
}
```
