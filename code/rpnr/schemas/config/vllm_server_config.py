from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class VLLMServerConfig:
    """Local vLLM serving knobs for ``vllm serve``."""

    port: int = 8000
    gpu_memory_utilization: float = 0.85
    log_path: str = "/scratch/vllm-qwen3-8b.log"
