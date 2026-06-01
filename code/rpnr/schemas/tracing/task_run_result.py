from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from rpnr.schemas.tracing.task_run_status import TaskRunStatus


@dataclass(frozen=True, kw_only=True)
class TaskRunResult:
    """Outcome of running one task through the agent.

    ``trace_path`` is set when a usable ``.jsonl`` was written (status
    ``ok`` always; ``fail``/``timeout`` may have a partial trace).
    ``failure_sidecar`` is set when a ``.failed.json`` was written.
    Both ``None`` for ``skip``.
    """

    task_id: str
    status: TaskRunStatus
    trace_path: Path | None = None
    failure_sidecar: Path | None = None
