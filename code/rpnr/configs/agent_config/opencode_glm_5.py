from rpnr.configs.common.apis import OPENCODE
from rpnr.configs.common.models import GLM_5
from rpnr.schemas.config.agent_config import AgentConfig


OPENCODE_GLM_5 = AgentConfig(
    model=GLM_5,
    llm_api=OPENCODE,
    local_vllm_server=None,
)
