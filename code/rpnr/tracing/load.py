"""Rehydrate a ``BatchRunResult`` from an on-disk run directory.

``run_batch`` returns a ``BatchRunResult`` in memory; that object goes
away when the Python process ends. For workflows that re-attach to a
previously-completed run ("three days later I want to re-judge those
traces") this loader walks ``run_dir`` and reconstructs the same
``BatchRunResult`` shape so downstream code (``judge_batch``,
``judge_batch_multi``, aggregators) doesn't care whether the run just
finished or was loaded from disk.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from rpnr.schemas import BatchRunResult, TaskRunResult
from rpnr.tracing.layout import (
    FAILED_SUFFIX,
    FAILURES_SUBDIR,
    TRACES_SUBDIR,
    parse_trace_name,
)


def load_run(run_dir: Path | str) -> BatchRunResult:
    """Reconstruct a ``BatchRunResult`` from a previously-written run dir.

    Reads ``run.json`` for provenance (started_at, finished_at,
    config_name, artefact_warnings) and re-walks ``traces/`` +
    ``failures/`` to rebuild the per-task ``TaskRunResult`` list.

    ``run.json`` is optional: archived result dirs (notably
    ``runs/results/<CONFIG>/``) ship only ``traces/`` + ``judgments/``
    with no provenance file. When it's absent, provenance is synthesised
    — ``config_name`` is recovered from the trace filenames' config
    segment (falling back to the directory name) so re-judge output
    paths still line up, and the timestamps default to the epoch. The
    ``traces/`` and ``failures/`` dirs are walked best-effort either way.
    """
    run_dir = Path(run_dir).resolve()
    run_json = run_dir / "run.json"
    meta: dict[str, object] = {}
    run_json_path: Path | None = None
    if run_json.exists():
        meta = json.loads(run_json.read_text())
        run_json_path = run_json

    started_at = _parse_iso(meta.get("started_at"))
    finished_at = _parse_iso(meta.get("finished_at")) or started_at
    config_name = meta.get("config_name") or _infer_config_name(run_dir)
    artefact_warnings = tuple(meta.get("artefact_warnings", []) or [])

    results = _rebuild_task_results(run_dir)

    return BatchRunResult(
        run_dir=run_dir,
        run_id=run_dir.name,
        config_name=config_name,
        started_at=started_at,
        finished_at=finished_at,
        results=results,
        run_json_path=run_json_path,
        artefact_warnings=artefact_warnings,
    )


def _infer_config_name(run_dir: Path) -> str:
    """Recover the config_name from trace filenames when run.json is gone.

    Trace names are ``<config>__<task_id>[__<ts>].jsonl``; the leading
    segment is the config. Fall back to the run dir's own name.
    """
    traces_dir = run_dir / TRACES_SUBDIR
    if traces_dir.is_dir():
        for tp in sorted(traces_dir.glob("*.jsonl")):
            parsed = parse_trace_name(tp)
            if parsed is not None and parsed[0]:
                return parsed[0]
    return run_dir.name


def _rebuild_task_results(run_dir: Path) -> tuple[TaskRunResult, ...]:
    """Walk traces/ and failures/ to rebuild one TaskRunResult per task."""
    traces_dir = run_dir / TRACES_SUBDIR
    failures_dir = run_dir / FAILURES_SUBDIR

    # task_id -> trace path (only canonical, non-empty)
    trace_for: dict[str, Path] = {}
    if traces_dir.is_dir():
        for tp in sorted(traces_dir.glob("*.jsonl")):
            parsed = parse_trace_name(tp)
            if parsed is None:
                continue
            _config_name, task_id, _ts = parsed
            if tp.stat().st_size == 0:
                continue
            # Keep the latest trace per task_id (sorted ascending → last wins).
            trace_for[task_id] = tp

    # task_id -> failure sidecar path
    failure_for: dict[str, Path] = {}
    if failures_dir.is_dir():
        for fp in sorted(failures_dir.glob(f"*{FAILED_SUFFIX}")):
            stem = fp.name[: -len(FAILED_SUFFIX)]
            parts = stem.split("__")
            # Canonical <config>__<task_id>__<ts> or archived <config>__<task_id>.
            if len(parts) == 3 and all(parts):
                task_id = parts[1]
            elif len(parts) == 2 and all(parts):
                task_id = parts[1]
            else:
                continue
            failure_for[task_id] = fp

    results: list[TaskRunResult] = []
    for task_id in sorted(set(trace_for) | set(failure_for)):
        tp = trace_for.get(task_id)
        fp = failure_for.get(task_id)
        status = _infer_status(trace_path=tp, failure_path=fp)
        results.append(TaskRunResult(
            task_id=task_id,
            status=status,
            trace_path=tp,
            failure_sidecar=fp,
        ))
    return tuple(results)


def _infer_status(*, trace_path: Path | None, failure_path: Path | None) -> str:
    """Best-effort recovery of the TaskRunStatus for one task.

    - trace only → ``ok``
    - failure only → read the sidecar's ``status`` field (``fail`` /
      ``timeout``); default ``fail`` if unparseable
    - both present (partial trace + failure) → trust the failure sidecar
    """
    if trace_path is not None and failure_path is None:
        return "ok"
    if failure_path is not None:
        try:
            payload = json.loads(failure_path.read_text())
            status = payload.get("status")
            if status in {"fail", "timeout"}:
                return status
        except Exception:
            pass
        return "fail"
    return "skip"


def _parse_iso(value: object) -> datetime:
    """Parse an ISO-8601 string back into a datetime; epoch on failure."""
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value)
        except ValueError:
            pass
    return datetime.fromtimestamp(0)


__all__ = ["load_run"]
