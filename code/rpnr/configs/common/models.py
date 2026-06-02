from rpnr.schemas.config.model_profile import ModelProfile


QWEN3_8B_16K = ModelProfile(
    ref="Qwen/Qwen3-8B",
    max_model_len=16384,
    tool_call_parser="qwen3_xml",
    enable_auto_tool_choice=True,
)

QWEN3_8B_32K = ModelProfile(
    ref="Qwen/Qwen3-8B",
    max_model_len=32768,
    tool_call_parser="qwen3_xml",
    enable_auto_tool_choice=True,
)

DEEPSEEK_V4_FLASH = ModelProfile(
    ref="deepseek-v4-flash",
    max_model_len=1_000_000,
)

DEEPSEEK_V4_FLASH_FREE = ModelProfile(
    ref="deepseek-v4-flash-free",
    max_model_len=1_000_000,
)

DEEPSEEK_V4_PRO = ModelProfile(
    ref="deepseek-v4-pro",
    max_model_len=1_000_000,
)

GLM_5_1 = ModelProfile(
    ref="glm-5.1",
    max_model_len=128_000,
)

GLM_5 = ModelProfile(
    ref="glm-5",
    max_model_len=128_000,
)

KIMI_K2_6 = ModelProfile(
    ref="kimi-k2.6",
    max_model_len=128_000,
)

KIMI_K2_5 = ModelProfile(
    ref="kimi-k2.5",
    max_model_len=128_000,
)

MINIMAX_M2_7 = ModelProfile(
    ref="minimax-m2.7",
    max_model_len=128_000,
)

MINIMAX_M2_5 = ModelProfile(
    ref="minimax-m2.5",
    max_model_len=128_000,
)

MINIMAX_M3_FREE = ModelProfile(
    ref="minimax-m3-free",
    max_model_len=1_000_000,
)

MIMO_V2_PRO = ModelProfile(
    ref="mimo-v2-pro",
    max_model_len=128_000,
)

MIMO_V2_OMNI = ModelProfile(
    ref="mimo-v2-omni",
    max_model_len=128_000,
)

MIMO_V2_5_PRO = ModelProfile(
    ref="mimo-v2.5-pro",
    max_model_len=128_000,
)

MIMO_V2_5 = ModelProfile(
    ref="mimo-v2.5",
    max_model_len=128_000,
)

MIMO_V2_5_FREE = ModelProfile(
    ref="mimo-v2.5-free",
    max_model_len=128_000,
)

NEMOTRON_3_SUPER_FREE = ModelProfile(
    ref="nemotron-3-super-free",
    max_model_len=1_000_000,
)

QWEN3_6_PLUS = ModelProfile(
    ref="qwen3.6-plus",
    max_model_len=128_000,
)

QWEN3_5_PLUS = ModelProfile(
    ref="qwen3.5-plus",
    max_model_len=128_000,
)

HY3_PREVIEW = ModelProfile(
    ref="hy3-preview",
    max_model_len=128_000,
)


__all__ = [
    "DEEPSEEK_V4_FLASH",
    "DEEPSEEK_V4_FLASH_FREE",
    "DEEPSEEK_V4_PRO",
    "GLM_5",
    "GLM_5_1",
    "HY3_PREVIEW",
    "KIMI_K2_5",
    "KIMI_K2_6",
    "MIMO_V2_5",
    "MIMO_V2_5_FREE",
    "MIMO_V2_5_PRO",
    "MIMO_V2_OMNI",
    "MIMO_V2_PRO",
    "MINIMAX_M2_5",
    "MINIMAX_M2_7",
    "MINIMAX_M3_FREE",
    "NEMOTRON_3_SUPER_FREE",
    "QWEN3_5_PLUS",
    "QWEN3_8B_16K",
    "QWEN3_8B_32K",
    "QWEN3_6_PLUS",
]
