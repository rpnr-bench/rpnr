from rpnr.configs.common.apis import OPENCODE
from rpnr.configs.common.models import NEMOTRON_3_SUPER_FREE
from rpnr.schemas.config.agent_config import AgentConfig


OPENCODE_NEMOTRON_3_SUPER_FREE = AgentConfig(
    model=NEMOTRON_3_SUPER_FREE,
    llm_api=OPENCODE,
    local_vllm_server=None,
)
