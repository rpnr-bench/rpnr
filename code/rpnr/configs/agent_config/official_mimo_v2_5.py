from rpnr.configs.common.apis import OFFICIAL_MIMO
from rpnr.configs.common.models import MIMO_V2_5
from rpnr.schemas.config.agent_config import AgentConfig


OFFICIAL_MIMO_V2_5 = AgentConfig(
    model=MIMO_V2_5,
    llm_api=OFFICIAL_MIMO,
)
