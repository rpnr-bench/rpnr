from rpnr.configs.common.apis import OPENCODE_FREE
from rpnr.configs.common.models import DEEPSEEK_V4_FLASH_FREE
from rpnr.schemas.config.agent_config import AgentConfig


OPENCODE_DEEPSEEK_V4_FLASH_FREE = AgentConfig(
    model=DEEPSEEK_V4_FLASH_FREE,
    llm_api=OPENCODE_FREE,
    local_vllm_server=None,
)
