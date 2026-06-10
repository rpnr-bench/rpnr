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
    """Decompose a trace filename into ``(config, task_id, timestamp)``.

    Both canonical ``<config>__<task_id>__<ts>.jsonl`` names and archived
    ``<config>__<task_id>.jsonl`` names are accepted. Archived names return
    an empty timestamp. Returns ``None`` for unsupported names, notably
    ``.failed.json`` sidecars.
    """
    name = path.name
    if not name.endswith(TRACE_SUFFIX) or ".failed" in name:
        return None
    stem = name[: -len(TRACE_SUFFIX)]
    parts = stem.split("__")
    if len(parts) == 2 and all(parts):
        return parts[0], parts[1], ""
    if len(parts) != 3 or not all(parts):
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


AGGREGATES_SUBDIR = "aggregates"
SPEC_META_FILENAME = "meta.json"
SPEC_INDEX_FILENAME = "index.csv"
SPEC_USAGE_JSON_FILENAME = "usage.json"
SPEC_USAGE_CSV_FILENAME = "usage.csv"


def _slug(value: str) -> str:
    """Reduce ``value`` to a filename-safe lowercase token."""
    parts: list[str] = []
    current: list[str] = []
    for ch in value.lower():
        if ch.isalnum():
            current.append(ch)
        else:
            if current:
                parts.append("".join(current))
                current = []
    if current:
        parts.append("".join(current))
    return "_".join(parts) if parts else "unknown"


def judge_spec_slug(
    *,
    kind: str,
    model_name: str,
    judge_id: int,
    rule_tier: str | None = None,
) -> str:
    """Compose the per-spec output directory name.

    For LLM judges:   ``llm__<model_slug>__<judge_id:03d>``
    For rule judges:  ``rule__<tier>__<judge_id:03d>``

    Deliberately does NOT include the batch ``run_id`` so that a second
    ``judge_batch_multi`` call with the same spec lands in the same
    directory — this is what makes rate-limit retries Just Work
    (``resume=True`` then picks up only the unfinished tasks). The
    batch ``run_id`` is still recorded in the spec's ``meta.json`` for
    provenance.
    """
    if kind == "rule":
        flavour = rule_tier or "strict"
    else:
        flavour = _slug(model_name)
    return f"{kind}__{flavour}__{judge_id:03d}"


def judge_spec_dir(
    run_dir: Path,
    *,
    kind: str,
    model_name: str,
    judge_id: int,
    rule_tier: str | None = None,
) -> Path:
    """Return (and create) the per-spec output directory under
    ``runs/<run_id>/judgments/``.
    """
    slug = judge_spec_slug(
        kind=kind,
        model_name=model_name,
        judge_id=judge_id,
        rule_tier=rule_tier,
    )
    d = run_dir / JUDGMENTS_SUBDIR / slug
    d.mkdir(parents=True, exist_ok=True)
    return d


def judge_aggregates_dir(run_dir: Path) -> Path:
    """``runs/<run_id>/judgments/aggregates/`` — for cross-spec rollups."""
    d = run_dir / JUDGMENTS_SUBDIR / AGGREGATES_SUBDIR
    d.mkdir(parents=True, exist_ok=True)
    return d


def spec_judgment_path(spec_dir: Path, *, config_name: str, task_id: str) -> Path:
    """Per-task judgment file inside one spec directory.

    Drops the ``ts`` segment that flat-layout judgments carry — the
    timestamp now lives in the parent directory name.
    """
    return spec_dir / f"{config_name}__{task_id}{JUDGMENT_SUFFIX}"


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
