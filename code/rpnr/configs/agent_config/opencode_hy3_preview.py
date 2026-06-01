from rpnr.configs.common.apis import OPENCODE
from rpnr.configs.common.models import HY3_PREVIEW
from rpnr.schemas.config.agent_config import AgentConfig


OPENCODE_HY3_PREVIEW = AgentConfig(
    model=HY3_PREVIEW,
    llm_api=OPENCODE,
    local_vllm_server=None,
)
