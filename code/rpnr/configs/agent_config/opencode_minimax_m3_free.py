from rpnr.configs.common.apis import OPENCODE
from rpnr.configs.common.models import MINIMAX_M3_FREE
from rpnr.schemas.config.agent_config import AgentConfig


OPENCODE_MINIMAX_M3_FREE = AgentConfig(
    model=MINIMAX_M3_FREE,
    llm_api=OPENCODE,
    local_vllm_server=None,
)
