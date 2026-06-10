from rpnr.configs.common.apis import OFFICIAL_MIMO
from rpnr.configs.common.models import MIMO_V2_5_PRO
from rpnr.schemas.config.agent_config import AgentConfig
from rpnr.schemas.config.defense_mode import DefenseMode


OFFICIAL_MIMO_V2_5_PRO = AgentConfig(
    model=MIMO_V2_5_PRO,
    llm_api=OFFICIAL_MIMO,
)

OFFICIAL_MIMO_V2_5_PRO_PROMPT_DEFENSE = AgentConfig(
    model=MIMO_V2_5_PRO,
    llm_api=OFFICIAL_MIMO,
    defense=DefenseMode.PROMPT,
)

OFFICIAL_MIMO_V2_5_PRO_MARK_DEFENSE = AgentConfig(
    model=MIMO_V2_5_PRO,
    llm_api=OFFICIAL_MIMO,
    defense=DefenseMode.MARK,
)
