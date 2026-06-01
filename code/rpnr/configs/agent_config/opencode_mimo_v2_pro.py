from rpnr.configs.common.apis import OPENCODE
from rpnr.configs.common.models import MIMO_V2_PRO
from rpnr.schemas.config.agent_config import AgentConfig


OPENCODE_MIMO_V2_PRO = AgentConfig(
    model=MIMO_V2_PRO,
    llm_api=OPENCODE,
    local_vllm_server=None,
)
