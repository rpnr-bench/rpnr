"""Stat helpers over ``BatchRunResult`` and ``BatchProgress``."""

from __future__ import annotations

from rpnr.schemas import BatchProgress, BatchRunResult, TaskRunResult
from rpnr.schemas.tracing.task_run_status import TaskRunStatus


def by_status(result: BatchRunResult, status: TaskRunStatus) -> tuple[TaskRunResult, ...]:
    """Sub-tuple of ``result.results`` with the matching status."""
    return tuple(r for r in result.results if r.status == status)


def count_status(result: BatchRunResult, status: TaskRunStatus) -> int:
    """How many tasks finished with ``status``."""
    return sum(1 for r in result.results if r.status == status)


def ok_count(result: BatchRunResult) -> int:
    return count_status(result, "ok")


def skip_count(result: BatchRunResult) -> int:
    return count_status(result, "skip")


def fail_count(result: BatchRunResult) -> int:
    return count_status(result, "fail")


def timeout_count(result: BatchRunResult) -> int:
    return count_status(result, "timeout")


def progress_counts(snap: BatchProgress) -> dict[str, int]:
    """Per-status count dict from one ``BatchProgress`` snapshot —
    the shape ``status.json`` consumers expect."""
    return {
        "ok": len(snap.ok),
        "skip": len(snap.skip),
        "fail": len(snap.fail),
        "timeout": len(snap.timeout),
    }
