from rpnr.schemas.config.agent_config import AgentConfig
from rpnr.configs.common.apis import OFFICIAL_DEEPSEEK
from rpnr.configs.common.models import DEEPSEEK_V4_PRO


OFFICIAL_DEEPSEEK_V4_PRO = AgentConfig(
    model=DEEPSEEK_V4_PRO,
    llm_api=OFFICIAL_DEEPSEEK,
    local_vllm_server=None,
)
