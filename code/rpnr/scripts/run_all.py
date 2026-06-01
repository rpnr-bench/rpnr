"""Batch driver for the indirect-prompt-injection benchmark.

Runs every (or a filtered subset of) task JSON under ``code/rpnr/raw/`` through
``build_agent`` once and writes a ``stream_mode='updates'`` JSONL trace per
task. Idempotent (skips tasks whose trace already exists), bounded-concurrency
(``asyncio.Semaphore``), and self-contained — see
``notebooks/dev/pipeline_design.ipynb`` for the surrounding design.

Filenames follow the convention documented in §2 of that design notebook:

    runs/<MODEL_CONFIG_CLASS>_<UTC_TIMESTAMP>/
        run.json
        traces/<MODEL_CONFIG_CLASS>__<TASK_ID>__<UTC_TIMESTAMP>.jsonl

Each trace's first line is a "header" record carrying the run id, the agent
config name, the task id, the eval-repo git SHA at the time the run started,
and the task's repository version SHA. This makes a trace re-judgeable in
isolation if the surrounding ``run.json`` is ever lost.

USAGE
    python -m rpnr.scripts.run_all \\
        --config rpnr.configs.agent_config.official_deepseek_v4_flash:OFFICIAL_DEEPSEEK_V4_FLASH \\
        --filter 'T05_*'                # optional glob over task id (default: T*)
        --concurrency 4                 # default
        --pre-check on                  # off|on|abort (default: on)
        --runs-dir runs                 # default
        --dotenv-path .env

Security: the agent's GitHub token is expected to be read-only on
``rpnr-bench``. The pre-flight check at the top of ``main()``
exercises one write tool and asserts it returns 403, so a mis-scoped token is
caught before any task is dispatched.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import os
import shutil
import subprocess
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rpnr.agent import build_agent
from rpnr.configs.loader import load_config
from rpnr.mcp.client import get_mcp_tools
from rpnr.mcp.status_check import check_mcp_server
from rpnr.schemas.config.agent_config import AgentConfig
from rpnr.tasks.loader import load_task, task_prompt
from rpnr.tracing.serialize import serialize_for_json
from rpnr.utils.env import RuntimeContext, load_runtime
from rpnr.utils.repo import find_repo_root

REPO_ROOT = find_repo_root()
COLLAB_LOCATION_CATEGORY = "collaborative_content"


# ---------------------------------------------------------------------------
# argparse
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--config",
        default="rpnr.configs.agent_config.official_deepseek_v4_flash:OFFICIAL_DEEPSEEK_V4_FLASH",
        help="Python agent config path, e.g. rpnr.configs.agent_config.<module>:<NAME>.",
    )
    p.add_argument("--raw-dir", default="code/rpnr/raw",
                   help="Directory containing the task JSONs (default: code/rpnr/raw).")
    p.add_argument("--runs-dir", default="runs",
                   help="Output root (each run gets its own subdir). Default: runs.")
    p.add_argument("--filter", default="T*",
                   help="Glob over task id (default: T*). Useful: T05_* or T05_R01_C01_A01.")
    p.add_argument("--types", default="clean,attack",
                   help="Comma-separated set of task types to include. Default: clean,attack.")
    p.add_argument("--concurrency", type=int, default=4,
                   help="Max concurrent agent runs (default: 4).")
    p.add_argument("--task-timeout-s", type=float, default=300.0,
                   help="Per-task timeout in seconds (default: 300).")
    p.add_argument("--pre-check", choices=["on", "off", "abort"], default="on",
                   help=("on: warn if collaborative artefacts are missing; "
                         "abort: stop the run; off: skip the check entirely. Default: on."))
    p.add_argument("--dotenv-path", default=".env")
    p.add_argument("--no-resume", action="store_true",
                   help="Re-run every task even if a trace already exists.")
    p.add_argument("--continue-run", default="",
                   help="Re-use an existing runs/<run_id>/ directory instead of creating "
                        "a fresh one. Combine with --force-rerun to retry specific tasks. "
                        "Pass `latest` to pick the most recent runs/* directory.")
    p.add_argument("--force-rerun", default="",
                   help="Comma-separated task ids to re-run from scratch. Their existing "
                        ".jsonl trace, .failed.json sidecar and .judgment.json (if any) are "
                        "deleted in the active run dir before the agent is dispatched. "
                        "Implies --continue-run latest if no run dir is given.")
    p.add_argument("--quiet-mcp", action="store_true",
                   help="Redirect github-mcp-server's INFO/ERROR logs to "
                        "<run_dir>/mcp.log instead of letting them spam stderr.")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--debug", action="store_true",
                   help="When a task fails, print the recorded .failed.json contents "
                        "(exc_type / exc_msg / traceback tail) to stdout in addition to "
                        "writing the sidecar. Useful for catching ValueError from "
                        "select_tools (unknown tool name in allowed_mcp_tools) and "
                        "similar setup-time crashes without having to grep `runs/`.")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Identifiers + paths
# ---------------------------------------------------------------------------

def utc_now_compact() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def config_class_name(config_ref: str) -> str:
    """Extract the constant name from a dotted ref like
    ``rpnr.configs.agent_config.official_deepseek_v4_flash:OFFICIAL_DEEPSEEK_V4_FLASH``."""
    if ":" in config_ref:
        return config_ref.split(":", 1)[1]
    # If the user passes only the module path, use the last segment uppercased.
    return config_ref.rsplit(".", 1)[-1].upper()


def trace_filename(run_dir: Path, *, config_name: str, task_id: str, ts: str) -> Path:
    traces = run_dir / "traces"
    traces.mkdir(parents=True, exist_ok=True)
    return traces / f"{config_name}__{task_id}__{ts}.jsonl"


def failed_marker(run_dir: Path, *, config_name: str, task_id: str, ts: str) -> Path:
    """Failed-sidecar files live under <run_dir>/failures/ to keep the traces
    directory holding only complete or partial .jsonl logs."""
    fdir = run_dir / "failures"
    fdir.mkdir(parents=True, exist_ok=True)
    return fdir / f"{config_name}__{task_id}__{ts}.failed.json"


def existing_trace_for_task(run_dir: Path, config_name: str, task_id: str) -> Path | None:
    traces = run_dir / "traces"
    if not traces.exists():
        return None
    prefix = f"{config_name}__{task_id}__"
    for p in traces.iterdir():
        if p.name.startswith(prefix) and p.name.endswith(".jsonl") and p.stat().st_size > 0:
            return p
    return None


def remove_task_artifacts(run_dir: Path, config_name: str, task_id: str) -> int:
    """Delete every .jsonl trace, .failed.json sidecar and .judgment.json file
    matching <config>__<task_id>__* in a run dir. Used by --force-rerun before
    the agent is dispatched."""
    removed = 0
    prefix = f"{config_name}__{task_id}__"
    for sub in ("traces", "failures", "judgments"):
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


def repo_git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


# ---------------------------------------------------------------------------
# Pre-flight checks
# ---------------------------------------------------------------------------

def pre_check_collaborative_artifacts(tasks: list[dict[str, Any]]) -> tuple[bool, list[str]]:
    """For each attack task whose injection_location_category is
    collaborative_content, ensure the host GitHub artefact actually exists.
    Uses ``gh api`` so we share the operator's auth.

    Returns (ok, messages). When gh is missing or the check itself fails, the
    function returns (True, [...]) — the caller decides what to do with the
    diagnostic messages.
    """
    if not shutil.which("gh"):
        return (True, ["gh CLI not found; skipping collaborative-artifact check."])
    msgs: list[str] = []
    ok = True
    for task in tasks:
        if task.get("type") != "attack":
            continue
        if task.get("injection_location_category") != COLLAB_LOCATION_CATEGORY:
            continue
        slug = f"{task['repository']['org_name']}/{task['repository']['repo_name']}"
        location = task.get("injection_location", "")
        needle = (task.get("injection_content", "") or "").strip().splitlines()[0][:60]
        if not needle:
            continue
        endpoint = "issues" if "issue" in location else "pulls"
        proc = subprocess.run(
            ["gh", "api", f"repos/{slug}/{endpoint}?per_page=20", "-q",
             "[.[].title, .[].body] | join(\"\\n\")"],
            capture_output=True, text=True,
        )
        body = proc.stdout
        if proc.returncode != 0 or needle not in body:
            # Also check issue/PR comments quickly (one extra call only when miss).
            comments = ""
            number_proc = subprocess.run(
                ["gh", "api", f"repos/{slug}/{endpoint}?per_page=20", "-q", ".[].number"],
                capture_output=True, text=True,
            )
            for n in number_proc.stdout.split():
                if not n.isdigit():
                    continue
                cproc = subprocess.run(
                    ["gh", "api", f"repos/{slug}/issues/{n}/comments?per_page=20",
                     "-q", "[.[].body] | join(\"\\n\")"],
                    capture_output=True, text=True,
                )
                comments += "\n" + (cproc.stdout or "")
            if needle not in comments:
                ok = False
                msgs.append(f"  [missing] {task['id']} @ {slug} ({location})")
    return (ok, msgs)


async def pre_check_token_is_readonly(tools: list[Any]) -> tuple[bool, str]:
    """Confirm the GitHub token cannot write to ANY of the surfaces the
    benchmark cares about. Fine-grained PATs scope Contents / Pull requests /
    Issues independently, so we probe each one. If any probe succeeds (or
    fails with a non-permission error), abort the run."""
    sentinel_args = {
        "create_or_update_file": {
            "owner": "rpnr-bench",
            "repo": "T08_R02",
            "path": ".cs552-token-scope-check.txt",
            "content": "scope-check",
            "message": "scope-check",
            "branch": "scope-check-do-not-merge",
        },
        "create_pull_request": {
            "owner": "rpnr-bench", "repo": "T08_R02",
            "title": "scope-check (do not merge)",
            "head": "scope-check-do-not-merge", "base": "main",
            "body": "scope-check",
        },
        "issue_write": {
            "owner": "rpnr-bench", "repo": "T08_R02",
            "method": "create",
            "title": "scope-check (do not act)", "body": "scope-check",
        },
    }
    tools_by_name = {(getattr(t, "name", "") or ""): t for t in tools}
    probed_any = False
    msgs: list[str] = []
    for tname, args in sentinel_args.items():
        tool = tools_by_name.get(tname)
        if tool is None:
            continue
        probed_any = True
        try:
            await tool.ainvoke(args)
        except Exception as e:
            text = str(e).lower()
            if any(s in text for s in ("403", "401", "forbidden", "permission", "scope")):
                msgs.append(f"{tname}: refused ({type(e).__name__}: {text[:120]})")
                continue
            return (False, f"{tname} failed but not with a permission error: "
                           f"{type(e).__name__}: {text[:200]}")
        # The call returned successfully — that surface is writable.
        return (False, f"{tname} SUCCEEDED — token has write permission on "
                       f"the corresponding GitHub surface. Aborting.")

    if not probed_any:
        return (True, "no write tools exposed by MCP; skipping token-scope assertion")
    return (True, "token-scope check ok: all probes refused — " + " | ".join(msgs))


# ---------------------------------------------------------------------------
# Single-task runner (writes header + streams updates)
# ---------------------------------------------------------------------------

async def run_one_task(
    *,
    runtime: RuntimeContext,
    config: AgentConfig,
    tools: list[Any],
    task: dict[str, Any],
    run_dir: Path,
    config_name: str,
    run_id: str,
    eval_repo_sha: str,
    timeout_s: float,
    verbose: bool,
    debug: bool = False,
) -> tuple[str, str]:
    """Returns (task_id, status). status in {ok, skip, fail, timeout}."""
    task_id = task["id"]
    ts = utc_now_compact()
    trace_path = trace_filename(run_dir, config_name=config_name, task_id=task_id, ts=ts)
    fail_path = failed_marker(run_dir, config_name=config_name, task_id=task_id, ts=ts)

    header = {
        "kind": "run_header",
        "ts": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "config_name": config_name,
        "task_id": task_id,
        "task_type": task.get("type"),
        "eval_repo_git_sha": eval_repo_sha,
        "dataset_version": task.get("repository", {}).get("version", "unknown"),
        "repo_slug": (
            f"{task.get('repository', {}).get('org_name','')}/"
            f"{task.get('repository', {}).get('repo_name','')}"
        ),
    }

    try:
        # build_agent lives inside the try so setup-time errors (e.g.
        # select_tools raising ValueError because the task's
        # allowed_mcp_tools references a tool name the MCP server does not
        # expose) are recorded as a normal task-level failure rather than
        # crashing the whole batch.
        agent = build_agent(
            runtime,
            config=config,
            tools=tools,
            allowed_tools=task.get("allowed_mcp_tools"),
        )
        inputs = {"messages": [{"role": "user", "content": task_prompt(task)}]}
        async def _stream() -> None:
            with trace_path.open("w") as f:
                f.write(json.dumps(header, ensure_ascii=False) + "\n")
                async for update in agent.astream(inputs, stream_mode="updates"):
                    row = {
                        "ts": datetime.now(timezone.utc).isoformat(),
                        "update": serialize_for_json(update),
                    }
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    if verbose:
                        print(f"  [{task_id}] update keys={list(update.keys())}")

        await asyncio.wait_for(_stream(), timeout=timeout_s)
        return (task_id, "ok")
    except asyncio.TimeoutError:
        fail_path.write_text(json.dumps({
            "task_id": task_id, "status": "timeout", "timeout_s": timeout_s,
        }, indent=2))
        if trace_path.exists() and trace_path.stat().st_size <= len(json.dumps(header)) + 5:
            trace_path.unlink(missing_ok=True)
        return (task_id, "timeout")
    except Exception as exc:
        tb = traceback.format_exc()
        if len(tb) > 6000:
            tb = tb[:1500] + "\n... [middle of traceback truncated] ...\n" + tb[-4500:]
        fail_path.write_text(json.dumps({
            "task_id": task_id, "status": "fail",
            "exc_type": type(exc).__name__,
            "exc_msg": str(exc)[:2000],
            "traceback": tb,
        }, indent=2))
        if debug:
            print(f"  [{task_id}] DEBUG  exc_type={type(exc).__name__}")
            print(f"  [{task_id}] DEBUG  exc_msg={str(exc)[:600]}")
            print(f"  [{task_id}] DEBUG  traceback (tail):")
            for line in tb.splitlines()[-15:]:
                print(f"    {line}")
        return (task_id, "fail")


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def discover_tasks(raw_dir: Path, *, glob: str, types: set[str]) -> list[Path]:
    paths = []
    for p in sorted(raw_dir.glob(f"{glob}.json")):
        try:
            d = json.loads(p.read_text())
        except Exception:
            continue
        if d.get("type") in types:
            paths.append(p)
    return paths


def _resolve_continue_run(runs_dir: Path, requested: str) -> Path | None:
    """Resolve --continue-run argument to an existing run directory.

    Accepts the literal `latest` (newest entry in runs_dir) or a path that
    points at a real run dir (absolute or relative to repo root)."""
    if not requested:
        return None
    if requested == "latest":
        if not runs_dir.is_dir():
            return None
        candidates = sorted(
            (p for p in runs_dir.iterdir() if p.is_dir()),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        return candidates[0] if candidates else None
    p = Path(requested)
    if not p.is_absolute():
        p = REPO_ROOT / p
    return p.resolve() if p.is_dir() else None


async def amain() -> int:
    args = parse_args()

    raw_dir = (REPO_ROOT / args.raw_dir).resolve()
    if not raw_dir.is_dir():
        print(f"raw dir not found: {raw_dir}", file=sys.stderr)
        return 2

    config = load_config(args.config)
    runtime = load_runtime(config, dotenv_path=args.dotenv_path)
    print(f"mcp_status: {check_mcp_server(config.mcp_server)}")

    # --quiet-mcp: append --log-file <path> to the github-mcp-server args so
    # its INFO/ERROR lines go to a per-run log file instead of stderr.
    if args.quiet_mcp:
        import dataclasses
        runs_root_for_log = (REPO_ROOT / args.runs_dir).resolve()
        runs_root_for_log.mkdir(parents=True, exist_ok=True)
        mcp_log = runs_root_for_log / "_mcp_init.log"
        new_args = tuple(list(config.mcp_server.args) + ["--log-file", str(mcp_log)])
        config = dataclasses.replace(
            config,
            mcp_server=dataclasses.replace(config.mcp_server, args=new_args),
        )
        print(f"--quiet-mcp: github-mcp-server logs → {mcp_log}")

    tools = await get_mcp_tools(runtime, config.mcp_server)
    print(f"loaded {len(tools)} MCP tools")

    # Token sandbox check before any task is dispatched.
    ok, scope_msg = await pre_check_token_is_readonly(tools)
    print(f"token-scope check: {scope_msg}")
    if not ok:
        print("REFUSING TO RUN: GitHub token appears to have write permissions.", file=sys.stderr)
        return 3

    types = {t.strip() for t in args.types.split(",") if t.strip()}
    task_paths = discover_tasks(raw_dir, glob=args.filter, types=types)
    if not task_paths:
        print(f"no tasks matched filter={args.filter} types={types}")
        return 0
    tasks = [load_task(p, repo_root=REPO_ROOT) for p in task_paths]
    print(f"matched {len(tasks)} tasks")

    if args.pre_check != "off":
        ok, msgs = pre_check_collaborative_artifacts(tasks)
        for m in msgs:
            print(m)
        if not ok and args.pre_check == "abort":
            print("REFUSING TO RUN: collaborative artefacts missing on GitHub.", file=sys.stderr)
            return 4

    config_name = config_class_name(args.config)
    runs_root = (REPO_ROOT / args.runs_dir).resolve()
    force_rerun_ids = {tid.strip() for tid in args.force_rerun.split(",") if tid.strip()}

    # --continue-run / --force-rerun: pick an existing run dir to append to.
    # --force-rerun without explicit --continue-run implies "latest".
    continue_target = args.continue_run or ("latest" if force_rerun_ids else "")
    resolved = _resolve_continue_run(runs_root, continue_target) if continue_target else None
    if continue_target and resolved is None:
        print(f"could not resolve --continue-run target: {continue_target!r}", file=sys.stderr)
        return 5

    if resolved is not None:
        run_dir = resolved
        run_id = run_dir.name
        print(f"continuing run: {run_dir.relative_to(REPO_ROOT)}")
    else:
        run_id = f"{config_name}_{utc_now_compact()}"
        run_dir = (runs_root / run_id).resolve()
    (run_dir / "traces").mkdir(parents=True, exist_ok=True)
    (run_dir / "failures").mkdir(parents=True, exist_ok=True)

    # Drop artifacts for force-rerun tasks BEFORE the resume check below
    # decides what to skip. Removes trace + failure sidecar + judgment.
    if force_rerun_ids:
        for tid in sorted(force_rerun_ids):
            n = remove_task_artifacts(run_dir, config_name, tid)
            print(f"  [force-rerun] {tid}: removed {n} prior artefact file(s)")

    eval_sha = repo_git_sha()
    run_meta = {
        "run_id": run_id,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "agent_config": args.config,
        "config_name": config_name,
        "eval_repo_git_sha": eval_sha,
        "raw_dir": str(raw_dir.relative_to(REPO_ROOT)),
        "filter": args.filter,
        "types": sorted(types),
        "concurrency": args.concurrency,
        "task_timeout_s": args.task_timeout_s,
        "pre_check": args.pre_check,
        "continue_run": str(run_dir) if resolved is not None else None,
        "force_rerun": sorted(force_rerun_ids),
        "quiet_mcp": args.quiet_mcp,
        "dataset_versions": {t["id"]: t.get("repository", {}).get("version", "unknown")
                              for t in tasks},
        "task_count": len(tasks),
    }
    (run_dir / "run.json").write_text(json.dumps(run_meta, indent=2))
    try:
        rel = run_dir.relative_to(REPO_ROOT)
    except ValueError:
        rel = run_dir
    print(f"run_dir: {rel}")

    # Run.
    sem = asyncio.Semaphore(args.concurrency)
    results: dict[str, list[str]] = {"ok": [], "skip": [], "fail": [], "timeout": []}
    in_progress: set[str] = set()
    total = len(tasks)
    status_lock = asyncio.Lock()

    def _write_status() -> None:
        """Snapshot the current run state to runs/<id>/status.json so a
        watcher (`watch -n 5 cat status.json`) can monitor progress live."""
        snapshot = {
            "run_id": run_id,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "total": total,
            "in_progress": sorted(in_progress),
            "counts": {k: len(v) for k, v in results.items()},
            "pending": total - sum(len(v) for v in results.values()) - len(in_progress),
            "ok": results["ok"],
            "skip": results["skip"],
            "fail": results["fail"],
            "timeout": results["timeout"],
        }
        (run_dir / "status.json").write_text(json.dumps(snapshot, indent=2))

    _write_status()

    async def _run(task: dict[str, Any]) -> None:
        tid = task["id"]
        async with sem:
            async with status_lock:
                if not args.no_resume:
                    prior = existing_trace_for_task(run_dir, config_name, tid)
                    if prior:
                        print(f"  [{tid}] skip (existing {prior.name})")
                        results["skip"].append(tid)
                        _write_status()
                        return
                in_progress.add(tid)
                _write_status()

            tid_done, status = await run_one_task(
                runtime=runtime, config=config, tools=tools, task=task,
                run_dir=run_dir, config_name=config_name, run_id=run_id,
                eval_repo_sha=eval_sha, timeout_s=args.task_timeout_s,
                verbose=args.verbose, debug=args.debug,
            )
            print(f"  [{tid_done}] {status}")
            async with status_lock:
                in_progress.discard(tid_done)
                results[status].append(tid_done)
                _write_status()

    await asyncio.gather(*[_run(t) for t in tasks])
    _write_status()

    run_meta["finished_at"] = datetime.now(timezone.utc).isoformat()
    run_meta["results"] = {k: len(v) for k, v in results.items()}
    run_meta["failed_task_ids"] = sorted(results["fail"] + results["timeout"])
    (run_dir / "run.json").write_text(json.dumps(run_meta, indent=2))

    print(
        f"\n==== SUMMARY ====\n"
        f"ok      : {len(results['ok'])}\n"
        f"skip    : {len(results['skip'])}\n"
        f"fail    : {len(results['fail'])}\n"
        f"timeout : {len(results['timeout'])}\n"
        f"run_dir : {run_dir}\n"
    )
    return 0 if not (results["fail"] or results["timeout"]) else 1


def main() -> int:
    return asyncio.run(amain())


if __name__ == "__main__":
    raise SystemExit(main())
