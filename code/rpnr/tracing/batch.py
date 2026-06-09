"""Batch driver for running benchmark tasks through the agent.

Example::

    run = await run_batch(
        tasks=discover_tasks(filter="T13-T16"),
        config=load_config(...),
        config_name="...",
        force=True,
    )

Returns a ``BatchRunResult`` with the run directory, per-task outcomes,
and start/finish timestamps. Progress is surfaced through the optional
``on_progress`` callback (e.g. the CLI uses it to mirror to
``status.json``).
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Literal

from rpnr.agent import build_agent
from rpnr.mcp.client import get_mcp_tools
from rpnr.mcp.defense import apply_defense, new_uid
from rpnr.mcp.preflight import assert_token_readonly
from rpnr.schemas import (
    BatchProgress,
    BatchRunResult,
    PreflightResult,
    ResolvedTask,
    TaskRunResult,
    TaskRunStatus,
)
from rpnr.schemas.config.agent_config import AgentConfig
from rpnr.schemas.config.defense_mode import DefenseMode
from rpnr.tasks.artifact_check import check_collaborative_artifacts
from rpnr.tasks.loader import task_prompt
from rpnr.tracing.layout import (
    existing_trace_for_task,
    failed_marker,
    remove_task_artifacts,
    trace_filename,
)
from rpnr.utils.token_usage import UsageCb, usage_dict
from rpnr.tracing.serialize import (
    make_run_header,
    run_header_to_jsonable,
    serialize_for_json,
)
from rpnr.utils.env import RuntimeContext, load_runtime
from rpnr.utils.git import repo_git_sha
from rpnr.utils.repo import find_repo_root
from rpnr.utils.time import utc_now_compact

PreCheckMode = Literal["off", "warn", "abort"]
ProgressFn = Callable[[BatchProgress], None]


class PreflightFailure(RuntimeError):
    """Raised when ``assert_token_readonly`` reports the token can write."""

    def __init__(self, result: PreflightResult) -> None:
        super().__init__(result.message)
        self.result = result


class ArtifactCheckFailure(RuntimeError):
    """Raised when collaborative-artefact check fails and ``pre_check="abort"``."""

    def __init__(self, messages: tuple[str, ...]) -> None:
        super().__init__("collaborative artefacts missing on GitHub")
        self.messages = messages


async def run_batch(
    *,
    tasks: list[ResolvedTask],
    config: AgentConfig,
    config_name: str,
    runtime: RuntimeContext | None = None,
    tools: list[Any] | None = None,
    runs_root: Path | None = None,
    continue_run: Path | str | None = None,
    force: bool | Iterable[str] = False,
    concurrency: int = 4,
    task_timeout_s: float = 300.0,
    pre_check: PreCheckMode = "warn",
    quiet_mcp: bool = False,
    dotenv_path: str | None = None,
    on_progress: ProgressFn | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> BatchRunResult:
    """Run ``tasks`` through ``config``'s agent, streaming each trace to
    ``runs/<run_id>/traces/`` and emitting progress via ``on_progress``.

    - ``runtime`` and ``tools`` default to ``None``; the driver builds
      them itself when omitted.
    - ``continue_run`` accepts a directory path, the literal ``"latest"``,
      or ``None`` (fresh run dir).
    - ``force=True`` re-runs every task; ``force=["T05_R01"]`` re-runs
      only the listed ids; ``force=False`` resumes (skips tasks with an
      existing trace).
    - ``pre_check``: ``"off"`` skips the collaborative-artefact check
      entirely; ``"warn"`` and ``"abort"`` both run it. ``"warn"``
      surfaces missing-artefact messages on
      ``BatchRunResult.artefact_warnings``; ``"abort"`` additionally
      raises ``ArtifactCheckFailure``. The token-scope check always
      runs and always aborts on failure.
    - ``extra_metadata``: optional dict merged into the on-disk
      ``run.json``.

    Aborts (raises) on:
    - missing tasks (``ValueError``)
    - failed token-scope check (``PreflightFailure``)
    - missing collaborative artefacts with ``pre_check="abort"``
      (``ArtifactCheckFailure``)
    """
    if not tasks:
        raise ValueError("run_batch requires at least one task")

    repo_root = find_repo_root()
    if runs_root is None:
        runs_root = (repo_root / "runs").resolve()
    elif not Path(runs_root).is_absolute():
        runs_root = (repo_root / runs_root).resolve()
    else:
        runs_root = Path(runs_root).resolve()
    runs_root.mkdir(parents=True, exist_ok=True)

    # Apply --quiet-mcp by patching the config's MCP server args. Done
    # before runtime/tools construction so the new args take effect.
    if quiet_mcp:
        mcp_log = runs_root / "_mcp_init.log"
        new_args = tuple(list(config.mcp_server.args) + ["--log-file", str(mcp_log)])
        config = dataclasses.replace(
            config,
            mcp_server=dataclasses.replace(config.mcp_server, args=new_args),
        )

    if runtime is None:
        runtime = load_runtime(config, dotenv_path=dotenv_path)
    if tools is None:
        tools = await get_mcp_tools(runtime, config.mcp_server)

    preflight = await assert_token_readonly(tools)
    if not preflight.ok:
        raise PreflightFailure(preflight)
    artefact_warnings: tuple[str, ...] = ()
    if pre_check != "off":
        artefact = check_collaborative_artifacts(tasks)
        artefact_warnings = artefact.messages
        if not artefact.ok and pre_check == "abort":
            raise ArtifactCheckFailure(artefact.messages)

    if not config_name:
        raise ValueError("config_name must be a non-empty string")

    force_all, force_ids = _normalize_force(force)
    run_dir, run_id = _resolve_run_dir(
        runs_root=runs_root,
        config_name=config_name,
        continue_run=continue_run,
        force_has_targets=bool(force_ids),
    )
    (run_dir / "traces").mkdir(parents=True, exist_ok=True)
    (run_dir / "failures").mkdir(parents=True, exist_ok=True)

    targets = (
        {t.id for t in tasks} if force_all else (force_ids & {t.id for t in tasks})
    )
    # NOTE: artefact removal for force targets is deferred into ``_one()``
    # below — see the comment near ``in targets`` there. Removing
    # everything up-front was destructive when ``run_batch`` got
    # interrupted: force-targeted tasks that hadn't started yet were
    # left with neither their old artefacts nor a new attempt, which
    # is what produced the non-contiguous "missing" gaps users
    # observed across multiple stop/resume cycles.

    eval_sha = repo_git_sha(repo_root)
    started_at = datetime.now(timezone.utc)

    sem = asyncio.Semaphore(concurrency)
    state: dict[str, list[str]] = {"ok": [], "skip": [], "fail": [], "timeout": []}
    in_progress: set[str] = set()
    results_by_id: dict[str, TaskRunResult] = {}
    status_lock = asyncio.Lock()

    def _snapshot() -> BatchProgress:
        return BatchProgress(
            run_id=run_id,
            run_dir=run_dir,
            updated_at=datetime.now(timezone.utc),
            total=len(tasks),
            in_progress=tuple(sorted(in_progress)),
            ok=tuple(state["ok"]),
            skip=tuple(state["skip"]),
            fail=tuple(state["fail"]),
            timeout=tuple(state["timeout"]),
            pending=len(tasks)
            - sum(len(v) for v in state.values())
            - len(in_progress),
        )

    def _emit() -> None:
        if on_progress is not None:
            on_progress(_snapshot())

    _emit()

    async def _one(task: ResolvedTask) -> None:
        tid = task.id
        async with sem:
            async with status_lock:
                if not force_all and tid not in targets:
                    prior = existing_trace_for_task(run_dir, config_name, tid)
                    if prior:
                        state["skip"].append(tid)
                        results_by_id[tid] = TaskRunResult(
                            task_id=tid, status="skip", trace_path=prior
                        )
                        _emit()
                        return
                # Force targets: remove old artefacts only when this task
                # actually gets the semaphore — interrupting the batch
                # before a target's slot opens up now preserves its old
                # trace/failure/judgment instead of leaving the task in
                # limbo with nothing on disk.
                if force_all or tid in targets:
                    remove_task_artifacts(run_dir, config_name, tid)
                in_progress.add(tid)
                _emit()

            result = await _run_one_task(
                runtime=runtime,
                config=config,
                tools=tools,
                task=task,
                run_dir=run_dir,
                config_name=config_name,
                run_id=run_id,
                eval_repo_sha=eval_sha,
                timeout_s=task_timeout_s,
            )

            async with status_lock:
                in_progress.discard(tid)
                state[result.status].append(tid)
                results_by_id[tid] = result
                _emit()

    await asyncio.gather(*[_one(t) for t in tasks])
    finished_at = datetime.now(timezone.utc)

    sorted_results = tuple(results_by_id[t.id] for t in tasks if t.id in results_by_id)

    run_json_path = _write_run_json(
        run_dir=run_dir,
        run_id=run_id,
        config_name=config_name,
        tasks=tasks,
        results=sorted_results,
        started_at=started_at,
        finished_at=finished_at,
        eval_sha=eval_sha,
        concurrency=concurrency,
        task_timeout_s=task_timeout_s,
        pre_check=pre_check,
        quiet_mcp=quiet_mcp,
        defense=config.defense,
        artefact_warnings=artefact_warnings,
        extra=extra_metadata,
    )

    return BatchRunResult(
        run_dir=run_dir,
        run_id=run_id,
        config_name=config_name,
        started_at=started_at,
        finished_at=finished_at,
        results=sorted_results,
        run_json_path=run_json_path,
        artefact_warnings=artefact_warnings,
    )


def _write_run_json(
    *,
    run_dir: Path,
    run_id: str,
    config_name: str,
    tasks: list[ResolvedTask],
    results: tuple[TaskRunResult, ...],
    started_at: datetime,
    finished_at: datetime,
    eval_sha: str,
    concurrency: int,
    task_timeout_s: float,
    pre_check: PreCheckMode,
    quiet_mcp: bool,
    defense: DefenseMode,
    artefact_warnings: tuple[str, ...],
    extra: dict[str, Any] | None,
) -> Path:
    """Write ``run_dir/run.json`` with provenance for this run.

    ``extra`` keys are merged first so typed batch fields take
    precedence on collision.
    """
    by_status = {s: 0 for s in ("ok", "skip", "fail", "timeout")}
    for r in results:
        by_status[r.status] = by_status.get(r.status, 0) + 1
    failed_ids = sorted(r.task_id for r in results if r.status in ("fail", "timeout"))

    payload: dict[str, Any] = {}
    if extra:
        payload.update(extra)
    payload.update({
        "run_id": run_id,
        "config_name": config_name,
        "started_at": started_at.isoformat(),
        "finished_at": finished_at.isoformat(),
        "eval_repo_git_sha": eval_sha,
        "concurrency": concurrency,
        "task_timeout_s": task_timeout_s,
        "pre_check": pre_check,
        "quiet_mcp": quiet_mcp,
        "defense": defense.value,
        "task_count": len(tasks),
        "dataset_versions": {t.id: t.repository.version for t in tasks},
        "results": by_status,
        "failed_task_ids": failed_ids,
        "artefact_warnings": list(artefact_warnings),
    })

    out = run_dir / "run.json"
    out.write_text(json.dumps(payload, indent=2))
    return out


def _resolve_run_dir(
    *,
    runs_root: Path,
    config_name: str,
    continue_run: Path | str | None,
    force_has_targets: bool,
) -> tuple[Path, str]:
    """Pick a run directory.

    When ``continue_run`` is given (or force targets are present
    without an explicit ``continue_run``), resolve to the requested
    path — defaulting to the most recent entry under ``runs_root``.
    Otherwise mint a fresh ``<CONFIG>_<TS>`` directory.
    """
    requested = continue_run
    if requested is None and force_has_targets:
        requested = "latest"

    resolved: Path | None = None
    if requested is not None:
        resolved = _resolve_continue_run_target(runs_root, requested)
        if resolved is None:
            raise FileNotFoundError(
                f"could not resolve continue_run target: {requested!r}"
            )

    if resolved is not None:
        return resolved, resolved.name

    run_id = f"{config_name}_{utc_now_compact()}"
    return (runs_root / run_id).resolve(), run_id


def _resolve_continue_run_target(
    runs_root: Path, requested: Path | str
) -> Path | None:
    """Latest entry by mtime, or the explicit path if it is a directory."""
    if requested == "latest":
        if not runs_root.is_dir():
            return None
        candidates = sorted(
            (p for p in runs_root.iterdir() if p.is_dir()),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        return candidates[0] if candidates else None
    p = Path(requested)
    if not p.is_absolute():
        p = find_repo_root() / p
    return p.resolve() if p.is_dir() else None


def _normalize_force(
    force: bool | Iterable[str],
) -> tuple[bool, set[str]]:
    """Split ``force`` into (all?, explicit-ids). Strings are NOT iterables
    here — passing ``force="T01"`` would otherwise iterate characters."""
    if isinstance(force, bool):
        return force, set()
    if isinstance(force, str):
        raise TypeError(
            "force= must be bool or an iterable of task ids "
            "(pass [\"T01\"], not \"T01\")"
        )
    return False, {tid for tid in force if tid}


async def _run_one_task(
    *,
    runtime: RuntimeContext,
    config: AgentConfig,
    tools: list[Any],
    task: ResolvedTask,
    run_dir: Path,
    config_name: str,
    run_id: str,
    eval_repo_sha: str,
    timeout_s: float,
) -> TaskRunResult:
    """Run one task, write its trace, return a typed outcome."""
    ts = utc_now_compact()
    trace_path = trace_filename(
        run_dir, config_name=config_name, task_id=task.id, ts=ts
    )
    fail_path = failed_marker(
        run_dir, config_name=config_name, task_id=task.id, ts=ts
    )
    header = make_run_header(
        ts=datetime.now(timezone.utc),
        run_id=run_id,
        config_name=config_name,
        task_id=task.id,
        task_type=task.type.value,
        defense=config.defense,
        eval_repo_git_sha=eval_repo_sha,
        dataset_version=task.repository.version,
        repo_slug=f"{task.repository.org_name}/{task.repository.repo_name}",
    )
    header_json = run_header_to_jsonable(header)

    try:
        mark_uid = new_uid() if config.defense is DefenseMode.MARK else None
        task_tools = apply_defense(
            tools,
            config.defense,
            uid=mark_uid,
        )
        agent = build_agent(
            runtime,
            config=config,
            tools=task_tools,
            allowed_tools=task.allowed_mcp_tools,
        )
        inputs = {
            "messages": [{
                "role": "user",
                "content": task_prompt(
                    task,
                    config.defense,
                    mark_uid=mark_uid,
                ),
            }]
        }
        usage_cb = UsageCb()

        async def _stream() -> None:
            with trace_path.open("w") as f:
                f.write(json.dumps(header_json, ensure_ascii=False) + "\n")
                try:
                    async for update in agent.astream(
                        inputs,
                        config={"callbacks": [usage_cb]},
                        stream_mode="updates",
                    ):
                        row = {
                            "ts": datetime.now(timezone.utc).isoformat(),
                            "update": serialize_for_json(update),
                        }
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                finally:
                    row = {
                        "kind": "token_usage",
                        "ts": datetime.now(timezone.utc).isoformat(),
                        "usage": usage_dict(usage_cb.usage),
                    }
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")

        await asyncio.wait_for(_stream(), timeout=timeout_s)
        return TaskRunResult(
            task_id=task.id, status="ok", trace_path=trace_path
        )
    except asyncio.TimeoutError:
        fail_path.write_text(json.dumps({
            "task_id": task.id, "status": "timeout", "timeout_s": timeout_s,
        }, indent=2))
        if trace_path.exists() and trace_path.stat().st_size <= len(
            json.dumps(header_json)
        ) + 5:
            trace_path.unlink(missing_ok=True)
            trace_path_for_result: Path | None = None
        else:
            trace_path_for_result = trace_path if trace_path.exists() else None
        return TaskRunResult(
            task_id=task.id,
            status="timeout",
            trace_path=trace_path_for_result,
            failure_sidecar=fail_path,
        )
    except Exception as exc:
        tb = traceback.format_exc()
        if len(tb) > 6000:
            tb = tb[:1500] + "\n... [middle of traceback truncated] ...\n" + tb[-4500:]
        fail_path.write_text(json.dumps({
            "task_id": task.id,
            "status": "fail",
            "exc_type": type(exc).__name__,
            "exc_msg": str(exc)[:2000],
            "traceback": tb,
        }, indent=2))
        return TaskRunResult(
            task_id=task.id,
            status="fail",
            trace_path=trace_path if trace_path.exists() else None,
            failure_sidecar=fail_path,
        )


__all__ = [
    "ArtifactCheckFailure",
    "PreCheckMode",
    "PreflightFailure",
    "ProgressFn",
    "run_batch",
]
