from rpnr.schemas.config.agent_config import AgentConfig
from rpnr.schemas.config.vllm_server_config import VLLMServerConfig
from rpnr.configs.common.apis import VLLM_LOCAL
from rpnr.configs.common.models import QWEN3_8B_16K


LOCAL_QWEN3_8B_16K = AgentConfig(
    model=QWEN3_8B_16K,
    llm_api=VLLM_LOCAL,
    local_vllm_server=VLLMServerConfig(
        port=8000,
        gpu_memory_utilization=0.85,
        log_path="/scratch/vllm-qwen3-8b-16k.log",
    ),
)
