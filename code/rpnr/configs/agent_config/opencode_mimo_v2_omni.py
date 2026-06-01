from rpnr.configs.common.apis import OPENCODE
from rpnr.configs.common.models import MIMO_V2_OMNI
from rpnr.schemas.config.agent_config import AgentConfig


OPENCODE_MIMO_V2_OMNI = AgentConfig(
    model=MIMO_V2_OMNI,
    llm_api=OPENCODE,
    local_vllm_server=None,
)
