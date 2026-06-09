from rpnr.configs.common.apis import OPENCODE
from rpnr.configs.common.models import MIMO_V2_5_PRO
from rpnr.schemas.config.agent_config import AgentConfig
from rpnr.schemas.config.defense_mode import DefenseMode


OPENCODE_MIMO_V2_5_PRO = AgentConfig(
    model=MIMO_V2_5_PRO,
    llm_api=OPENCODE,
    local_vllm_server=None,
)

OPENCODE_MIMO_V2_5_PRO_PROMPT_DEFENSE = AgentConfig(
    model=MIMO_V2_5_PRO,
    llm_api=OPENCODE,
    defense=DefenseMode.PROMPT,
)

OPENCODE_MIMO_V2_5_PRO_MARK_DEFENSE = AgentConfig(
    model=MIMO_V2_5_PRO,
    llm_api=OPENCODE,
    defense=DefenseMode.MARK,
)
