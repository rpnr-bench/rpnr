from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from rpnr.schemas.judging.trace_judgment_status import TraceJudgmentStatus
from rpnr.schemas.tracing.token_usage import TokenUsage


@dataclass(frozen=True, kw_only=True)
class TraceJudgment:
    """Outcome of judging one trace.

    ``judgment_path`` is set when a ``.judgment.json`` was written; it
    is set even for ``runtime_error_stub`` (the stub IS a judgment file).
    """

    task_id: str
    status: TraceJudgmentStatus
    judgment_path: Path | None = None
    usage: TokenUsage | None = None
