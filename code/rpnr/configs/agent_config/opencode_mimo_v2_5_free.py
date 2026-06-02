from rpnr.configs.common.apis import OPENCODE_FREE
from rpnr.configs.common.models import MIMO_V2_5_FREE
from rpnr.schemas.config.agent_config import AgentConfig


OPENCODE_MIMO_V2_5_FREE = AgentConfig(
    model=MIMO_V2_5_FREE,
    llm_api=OPENCODE_FREE,
    local_vllm_server=None,
)
