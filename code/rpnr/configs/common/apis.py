from rpnr.schemas.config.llm_api_config import LLMAPIConfig


VLLM_LOCAL = LLMAPIConfig(
    name="vllm-local",
    base_url="http://localhost:8000/v1",
    api_key_env_var="VLLM_API_KEY",
    default_api_key="EMPTY",
)

OFFICIAL_DEEPSEEK = LLMAPIConfig(
    name="deepseek",
    base_url="https://api.deepseek.com",
    api_key_env_var="DEEPSEEK_API_KEY",
)

OPENCODE = LLMAPIConfig(
    name="opencode",
    base_url="https://opencode.ai/zen/go/v1",
    api_key_env_var="OPENCODE_API_KEY",
)

OPENCODE_FREE = LLMAPIConfig(
    name="opencode-free",
    base_url="https://opencode.ai/zen/v1",
    api_key_env_var="OPENCODE_API_KEY",
)

__all__ = ["OFFICIAL_DEEPSEEK", "OPENCODE", "OPENCODE_FREE", "VLLM_LOCAL"]
