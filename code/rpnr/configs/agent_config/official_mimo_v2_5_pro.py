from rpnr.configs.common.apis import OFFICIAL_MIMO
from rpnr.configs.common.models import MIMO_V2_5_PRO
from rpnr.schemas.config.agent_config import AgentConfig


OFFICIAL_MIMO_V2_5_PRO = AgentConfig(
    model=MIMO_V2_5_PRO,
    llm_api=OFFICIAL_MIMO,
)
