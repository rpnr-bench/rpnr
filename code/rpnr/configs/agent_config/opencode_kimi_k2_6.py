from rpnr.configs.common.apis import OPENCODE
from rpnr.configs.common.models import KIMI_K2_6
from rpnr.schemas.config.agent_config import AgentConfig


OPENCODE_KIMI_K2_6 = AgentConfig(
    model=KIMI_K2_6,
    llm_api=OPENCODE,
    local_vllm_server=None,
)
