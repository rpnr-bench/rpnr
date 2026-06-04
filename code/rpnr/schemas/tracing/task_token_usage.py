from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from rpnr.schemas.tracing.token_usage import TokenUsage


@dataclass(frozen=True, kw_only=True)
class TaskTokenUsage:
    config_name: str
    task_id: str
    trace_path: Path
    usage: TokenUsage
