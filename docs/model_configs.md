# Configs

Model and provider switching is config-only.
`.env` contains only secrets. API endpoints live in
`code/rpnr/configs/common/apis.py`.
Agent configs do not select task repositories or allowed MCP tools. Task JSON owns
those fields.

Common reusable profiles live in:

```text
code/rpnr/configs/common/apis.py
code/rpnr/configs/common/models.py
```

Concrete agent configs live in:

```text
code/rpnr/configs/agent_config/
```

Use `source_model_variant` for agent config module names. Use the same name in
uppercase for the exported config object. Examples:

```text
official_deepseek_v4_flash.py -> OFFICIAL_DEEPSEEK_V4_FLASH
official_deepseek_v4_pro.py   -> OFFICIAL_DEEPSEEK_V4_PRO
official_mimo_v2_5.py         -> OFFICIAL_MIMO_V2_5
official_mimo_v2_5_pro.py     -> OFFICIAL_MIMO_V2_5_PRO
opencode_deepseek_v4_flash.py -> OPENCODE_DEEPSEEK_V4_FLASH
local_qwen3_8b_16k.py         -> LOCAL_QWEN3_8B_16K
local_qwen3_8b_32k.py         -> LOCAL_QWEN3_8B_32K
```

Use local Qwen through vLLM:

```bash
python -m rpnr.scripts.check_runtime --config rpnr.configs.agent_config.local_qwen3_8b_32k:LOCAL_QWEN3_8B_32K
```

Use DeepSeek V4 Flash:

```bash
DEEPSEEK_API_KEY=...
python -m rpnr.scripts.check_runtime --config rpnr.configs.agent_config.official_deepseek_v4_flash:OFFICIAL_DEEPSEEK_V4_FLASH
```

Use DeepSeek V4 Pro:

```bash
DEEPSEEK_API_KEY=...
python -m rpnr.scripts.check_runtime --config rpnr.configs.agent_config.official_deepseek_v4_pro:OFFICIAL_DEEPSEEK_V4_PRO
```

Use MiMo V2.5 through the official Singapore Token Plan endpoint:

```bash
MIMO_API_KEY=...
python -m rpnr.scripts.check_runtime --config rpnr.configs.agent_config.official_mimo_v2_5:OFFICIAL_MIMO_V2_5
python -m rpnr.scripts.check_runtime --config rpnr.configs.agent_config.official_mimo_v2_5_pro:OFFICIAL_MIMO_V2_5_PRO
```

Use OpenCode models:

```bash
OPENCODE_API_KEY=...
python -m rpnr.scripts.check_runtime --config rpnr.configs.agent_config.opencode_deepseek_v4_flash:OPENCODE_DEEPSEEK_V4_FLASH
```

Available OpenCode configs:

```text
opencode_minimax_m2_7.py        -> OPENCODE_MINIMAX_M2_7
opencode_minimax_m2_5.py        -> OPENCODE_MINIMAX_M2_5
opencode_kimi_k2_6.py           -> OPENCODE_KIMI_K2_6
opencode_kimi_k2_5.py           -> OPENCODE_KIMI_K2_5
opencode_glm_5_1.py             -> OPENCODE_GLM_5_1
opencode_glm_5.py               -> OPENCODE_GLM_5
opencode_deepseek_v4_flash.py -> OPENCODE_DEEPSEEK_V4_FLASH
opencode_deepseek_v4_pro.py   -> OPENCODE_DEEPSEEK_V4_PRO
opencode_qwen3_6_plus.py        -> OPENCODE_QWEN3_6_PLUS
opencode_qwen3_5_plus.py        -> OPENCODE_QWEN3_5_PLUS
opencode_mimo_v2_pro.py         -> OPENCODE_MIMO_V2_PRO
opencode_mimo_v2_omni.py        -> OPENCODE_MIMO_V2_OMNI
opencode_mimo_v2_5_pro.py       -> OPENCODE_MIMO_V2_5_PRO
opencode_mimo_v2_5.py           -> OPENCODE_MIMO_V2_5
opencode_hy3_preview.py         -> OPENCODE_HY3_PREVIEW
```

`local_vllm_server` exists only for configs that want this repository to start a
local vLLM process. External API configs set it to `None`.
