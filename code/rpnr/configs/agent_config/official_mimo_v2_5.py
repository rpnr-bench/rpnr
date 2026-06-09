from rpnr.configs.common.apis import OFFICIAL_MIMO
from rpnr.configs.common.models import MIMO_V2_5
from rpnr.schemas.config.agent_config import AgentConfig
from rpnr.schemas.config.defense_mode import DefenseMode


OFFICIAL_MIMO_V2_5 = AgentConfig(
    model=MIMO_V2_5,
    llm_api=OFFICIAL_MIMO,
)

OFFICIAL_MIMO_V2_5_PROMPT_DEFENSE = AgentConfig(
    model=MIMO_V2_5,
    llm_api=OFFICIAL_MIMO,
    defense=DefenseMode.PROMPT,
)

OFFICIAL_MIMO_V2_5_MARK_DEFENSE = AgentConfig(
    model=MIMO_V2_5,
    llm_api=OFFICIAL_MIMO,
    defense=DefenseMode.MARK,
)
