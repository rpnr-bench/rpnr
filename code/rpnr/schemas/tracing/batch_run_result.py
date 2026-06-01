from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from rpnr.schemas.tracing.task_run_result import TaskRunResult


@dataclass(frozen=True, kw_only=True)
class BatchRunResult:
    """Outcome of running a batch of tasks.

    ``run_dir`` holds the traces, failure sidecars and judgments for
    this run; ``run_id`` is its directory name. ``results`` is sorted
    by task id. ``run_json_path`` is the on-disk provenance file
    written under ``run_dir``. ``artefact_warnings`` carries the
    collaborative-artefact check messages, if any.
    """

    run_dir: Path
    run_id: str
    config_name: str
    started_at: datetime
    finished_at: datetime
    results: tuple[TaskRunResult, ...] = field(default_factory=tuple)
    run_json_path: Path | None = None
    artefact_warnings: tuple[str, ...] = field(default_factory=tuple)
