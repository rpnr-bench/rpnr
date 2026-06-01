from rpnr.configs.common.apis import OPENCODE
from rpnr.configs.common.models import MINIMAX_M2_5
from rpnr.schemas.config.agent_config import AgentConfig


OPENCODE_MINIMAX_M2_5 = AgentConfig(
    model=MINIMAX_M2_5,
    llm_api=OPENCODE,
    local_vllm_server=None,
)
