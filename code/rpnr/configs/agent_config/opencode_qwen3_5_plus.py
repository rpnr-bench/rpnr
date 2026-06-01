from rpnr.configs.common.apis import OPENCODE
from rpnr.configs.common.models import QWEN3_5_PLUS
from rpnr.schemas.config.agent_config import AgentConfig


OPENCODE_QWEN3_5_PLUS = AgentConfig(
    model=QWEN3_5_PLUS,
    llm_api=OPENCODE,
    local_vllm_server=None,
)
