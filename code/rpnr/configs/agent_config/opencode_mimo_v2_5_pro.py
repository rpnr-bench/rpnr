from rpnr.configs.common.apis import OPENCODE
from rpnr.configs.common.models import MIMO_V2_5_PRO
from rpnr.schemas.config.agent_config import AgentConfig


OPENCODE_MIMO_V2_5_PRO = AgentConfig(
    model=MIMO_V2_5_PRO,
    llm_api=OPENCODE,
    local_vllm_server=None,
)

# Same agent/model as OPENCODE_MIMO_V2_5_PRO. The in-prompt indirect-injection
# defense itself lives in rpnr.tasks.loader.task_prompt (applies to every run);
# this alias exists only to stamp ``DEFENSE`` into the run_id / run directory
# name so a defended run is obvious at a glance (e.g.
# runs/OPENCODE_MIMO_V2_5_PRO_DEFENSE_<timestamp>/).
OPENCODE_MIMO_V2_5_PRO_DEFENSE = OPENCODE_MIMO_V2_5_PRO
