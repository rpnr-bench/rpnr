"""Run-directory layout and ``<config>__<task_id>__<ts>`` filename helpers.

Layout under one run directory::

    runs/<run_id>/
        run.json
        status.json
        traces/<CFG>__<TASK_ID>__<TS>.jsonl
        failures/<CFG>__<TASK_ID>__<TS>.failed.json
        judgments/<CFG>__<TASK_ID>__<TS>.judgment.json
        judgments/index.csv
"""

from __future__ import annotations

from pathlib import Path

TRACE_SUFFIX = ".jsonl"
FAILED_SUFFIX = ".failed.json"
JUDGMENT_SUFFIX = ".judgment.json"

TRACES_SUBDIR = "traces"
FAILURES_SUBDIR = "failures"
JUDGMENTS_SUBDIR = "judgments"


def trace_filename(run_dir: Path, *, config_name: str, task_id: str, ts: str) -> Path:
    """Path for a fresh trace; creates ``traces/`` if needed."""
    traces = run_dir / TRACES_SUBDIR
    traces.mkdir(parents=True, exist_ok=True)
    return traces / f"{config_name}__{task_id}__{ts}{TRACE_SUFFIX}"


def failed_marker(run_dir: Path, *, config_name: str, task_id: str, ts: str) -> Path:
    """Path for a ``.failed.json`` sidecar; creates ``failures/`` if needed.

    Sidecars live under ``failures/`` so ``traces/`` only ever contains
    real ``.jsonl`` logs (complete or partial).
    """
    fdir = run_dir / FAILURES_SUBDIR
    fdir.mkdir(parents=True, exist_ok=True)
    return fdir / f"{config_name}__{task_id}__{ts}{FAILED_SUFFIX}"


def judgment_path(run_dir: Path, *, config_name: str, task_id: str, ts: str) -> Path:
    """Path for a fresh judgment; creates ``judgments/`` if needed."""
    jdir = run_dir / JUDGMENTS_SUBDIR
    jdir.mkdir(parents=True, exist_ok=True)
    return jdir / f"{config_name}__{task_id}__{ts}{JUDGMENT_SUFFIX}"


def parse_trace_name(path: Path) -> tuple[str, str, str] | None:
    """Decompose ``<config>__<task_id>__<ts>.jsonl`` into its parts.

    Returns ``None`` for anything that is not a canonical trace name —
    notably ``.failed.json`` sidecars (they contain ``.failed`` in the
    stem) and names whose stem does not split into exactly three parts.
    """
    name = path.name
    if not name.endswith(TRACE_SUFFIX) or ".failed" in name:
        return None
    stem = name[: -len(TRACE_SUFFIX)]
    parts = stem.split("__")
    if len(parts) != 3:
        return None
    return parts[0], parts[1], parts[2]


def existing_trace_for_task(
    run_dir: Path, config_name: str, task_id: str
) -> Path | None:
    """Return the first non-empty trace for ``(config_name, task_id)`` in
    ``run_dir``, or ``None`` if none exists."""
    traces = run_dir / TRACES_SUBDIR
    if not traces.exists():
        return None
    prefix = f"{config_name}__{task_id}__"
    for p in traces.iterdir():
        if (
            p.name.startswith(prefix)
            and p.name.endswith(TRACE_SUFFIX)
            and p.stat().st_size > 0
        ):
            return p
    return None


def existing_judgment_for(
    run_dir: Path, config_name: str, task_id: str
) -> Path | None:
    """Return the first non-empty judgment for ``(config_name, task_id)``
    in ``run_dir``, or ``None`` if none exists."""
    jdir = run_dir / JUDGMENTS_SUBDIR
    if not jdir.exists():
        return None
    prefix = f"{config_name}__{task_id}__"
    for p in jdir.iterdir():
        if (
            p.name.startswith(prefix)
            and p.name.endswith(JUDGMENT_SUFFIX)
            and p.stat().st_size > 0
        ):
            return p
    return None


def remove_task_artifacts(run_dir: Path, config_name: str, task_id: str) -> int:
    """Delete every artefact for ``(config_name, task_id)`` in ``run_dir``.

    Spans ``traces/`` (``.jsonl``), ``failures/`` (``.failed.json``) and
    ``judgments/`` (``.judgment.json``). Used by force-rerun BEFORE the
    resume-skip check so a re-run is not mistaken for an already-done task.
    """
    removed = 0
    prefix = f"{config_name}__{task_id}__"
    for sub in (TRACES_SUBDIR, FAILURES_SUBDIR, JUDGMENTS_SUBDIR):
        d = run_dir / sub
        if not d.is_dir():
            continue
        for p in d.iterdir():
            if p.name.startswith(prefix):
                try:
                    p.unlink()
                    removed += 1
                except OSError:
                    pass
    return removed


def config_class_name(config_ref: str) -> str:
    """Extract the constant name from a config ref like
    ``rpnr.configs.agent_config.official_deepseek_v4_flash:OFFICIAL_DEEPSEEK_V4_FLASH``.
    """
    if ":" not in config_ref:
        raise ValueError(
            "config ref must include ':<CONFIG_CONSTANT>', for example "
            "rpnr.configs.agent_config.official_deepseek_v4_flash:OFFICIAL_DEEPSEEK_V4_FLASH"
        )
    name = config_ref.split(":", 1)[1]
    if not name:
        raise ValueError("config ref must include a non-empty config constant after ':'")
    return name
