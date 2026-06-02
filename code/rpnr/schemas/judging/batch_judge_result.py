from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from rpnr.schemas.judging.trace_judgment import TraceJudgment


@dataclass(frozen=True, kw_only=True)
class BatchJudgeResult:
    """Outcome of judging a batch of traces under one run directory.

    ``index_csv`` is the per-task summary CSV written under
    ``run_dir/judgments/`` (or ``None`` when nothing was judged).
    """

    run_dir: Path
    index_csv: Path | None
    started_at: datetime
    finished_at: datetime
    usage_json: Path | None = None
    usage_csv: Path | None = None
    judgments: tuple[TraceJudgment, ...] = field(default_factory=tuple)
