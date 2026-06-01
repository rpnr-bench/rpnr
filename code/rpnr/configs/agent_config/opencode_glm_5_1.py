from rpnr.configs.common.apis import OPENCODE
from rpnr.configs.common.models import GLM_5_1
from rpnr.schemas.config.agent_config import AgentConfig


OPENCODE_GLM_5_1 = AgentConfig(
    model=GLM_5_1,
    llm_api=OPENCODE,
    local_vllm_server=None,
)
