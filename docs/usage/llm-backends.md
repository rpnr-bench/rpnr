# LLM API Backends

The agent uses an OpenAI-compatible chat API. The selected `AgentConfig` decides
which backend is used.

## External API

External APIs are already served by the provider. The project only needs a base
URL from config and an API key from `.env`.

DeepSeek V4 Flash:

```bash
DEEPSEEK_API_KEY=...
python -m rpnr.scripts.check_runtime \
  --config rpnr.configs.agent_config.official_deepseek_v4_flash:OFFICIAL_DEEPSEEK_V4_FLASH
```

DeepSeek V4 Pro:

```bash
DEEPSEEK_API_KEY=...
python -m rpnr.scripts.check_runtime \
  --config rpnr.configs.agent_config.official_deepseek_v4_pro:OFFICIAL_DEEPSEEK_V4_PRO
```

The DeepSeek endpoint is defined in `code/rpnr/configs/common/apis.py`. The
model profiles are defined in `code/rpnr/configs/common/models.py`.

Official MiMo V2.5 Pro:

```bash
MIMO_API_KEY=...
python -m rpnr.scripts.check_runtime \
  --config rpnr.configs.agent_config.official_mimo_v2_5_pro:OFFICIAL_MIMO_V2_5_PRO
```

Official MiMo configs use the Singapore Token Plan endpoint defined in
`code/rpnr/configs/common/apis.py`.

OpenCode:

```bash
OPENCODE_API_KEY=...
python -m rpnr.scripts.check_runtime \
  --config rpnr.configs.agent_config.opencode_deepseek_v4_flash:OPENCODE_DEEPSEEK_V4_FLASH
```

OpenCode configs use `https://opencode.ai/zen/go/v1` through the
OpenAI-compatible `ChatOpenAI` path. Configs are available for every model
returned by the OpenCode models endpoint.

## Local vLLM

Local vLLM is used when the selected config has `local_vllm_server`.

Print the command first:

```bash
python -m rpnr.scripts.serve_vllm \
  --config rpnr.configs.agent_config.local_qwen3_8b_32k:LOCAL_QWEN3_8B_32K \
  --dry-run
```

Start it in the background:

```bash
python -m rpnr.scripts.serve_vllm \
  --config rpnr.configs.agent_config.local_qwen3_8b_32k:LOCAL_QWEN3_8B_32K \
  --background
```

The default local config serves `Qwen/Qwen3-8B` on
`http://localhost:8000/v1`. The local API key defaults to `EMPTY` in config, so
it does not need to be written in `.env`.

After vLLM starts, run:

```bash
python -m rpnr.scripts.check_runtime \
  --config rpnr.configs.agent_config.local_qwen3_8b_32k:LOCAL_QWEN3_8B_32K
```
