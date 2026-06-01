"""CLI entry point for ``rpnr.tracing.batch.run_batch``.

USAGE
    python -m rpnr.scripts.run_batch_cli \\
        --config rpnr.configs.agent_config.official_deepseek_v4_flash:OFFICIAL_DEEPSEEK_V4_FLASH \\
        --filter 'T05_*' --concurrency 4 --pre-check on
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from rpnr.configs.loader import load_config
from rpnr.mcp.status_check import check_mcp_server
from rpnr.schemas import BatchProgress, BatchRunResult
from rpnr.tasks.loader import discover_tasks
from rpnr.tracing.batch import (
    ArtifactCheckFailure,
    PreflightFailure,
    run_batch,
)
from rpnr.tracing.layout import config_class_name
from rpnr.tracing.summary import (
    fail_count,
    ok_count,
    progress_counts,
    skip_count,
    timeout_count,
)
from rpnr.utils.repo import find_repo_root

REPO_ROOT = find_repo_root()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--config",
        default="rpnr.configs.agent_config.official_deepseek_v4_flash:OFFICIAL_DEEPSEEK_V4_FLASH",
        help="Python agent config ref, e.g. rpnr.configs.agent_config.<module>:<NAME>.",
    )
    p.add_argument("--raw-dir", default="code/rpnr/raw",
                   help="Directory containing task JSONs (default: code/rpnr/raw).")
    p.add_argument("--runs-dir", default="runs",
                   help="Output root (each run gets its own subdir). Default: runs.")
    p.add_argument("--filter", default="T*",
                   help="Filter spec: glob (T05_*), range (T13-T16), or comma list. Default: T*.")
    p.add_argument("--types", default="clean,attack",
                   help="Comma-separated set of task types to include. Default: clean,attack.")
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--task-timeout-s", type=float, default=300.0)
    p.add_argument("--pre-check", choices=["on", "off", "abort"], default="on",
                   help="on: warn if collaborative artefacts are missing; abort: stop the run; "
                        "off: skip the check entirely. Default: on.")
    p.add_argument("--dotenv-path", default=".env")
    p.add_argument("--no-resume", action="store_true",
                   help="Re-run every matched task even if a trace already exists.")
    p.add_argument("--continue-run", default="",
                   help="Re-use an existing runs/<run_id>/. Pass `latest` for newest.")
    p.add_argument("--force-rerun", default="",
                   help="Comma-separated task ids to re-run from scratch. Implies "
                        "--continue-run latest if no run dir is given.")
    p.add_argument("--quiet-mcp", action="store_true",
                   help="Send github-mcp-server INFO/ERROR logs to <run_dir>/_mcp_init.log.")
    p.add_argument("--verbose", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    return asyncio.run(_amain(args))


async def _amain(args: argparse.Namespace) -> int:
    raw_dir = (REPO_ROOT / args.raw_dir).resolve()
    if not raw_dir.is_dir():
        print(f"raw dir not found: {raw_dir}", file=sys.stderr)
        return 2

    config = load_config(args.config)
    config_name = config_class_name(args.config)
    print(f"mcp_status: {check_mcp_server(config.mcp_server)}")

    types = tuple(t.strip() for t in args.types.split(",") if t.strip()) or None
    tasks = discover_tasks(filter=args.filter, types=types, raw_dir=raw_dir)
    if not tasks:
        print(f"no tasks matched filter={args.filter} types={types}")
        return 0
    print(f"matched {len(tasks)} tasks")

    force_ids = [tid.strip() for tid in args.force_rerun.split(",") if tid.strip()]
    if args.no_resume:
        force: bool | list[str] = True
    elif force_ids:
        force = force_ids
    else:
        force = False

    pre_check_mode = "warn" if args.pre_check == "on" else args.pre_check
    runs_root = (REPO_ROOT / args.runs_dir).resolve()
    runs_root.mkdir(parents=True, exist_ok=True)

    on_progress = _make_status_writer(verbose=args.verbose)

    extra_metadata = {
        "agent_config": args.config,
        "raw_dir": (
            str(raw_dir.relative_to(REPO_ROOT))
            if raw_dir.is_relative_to(REPO_ROOT) else str(raw_dir)
        ),
        "filter": args.filter,
        "types": [t.strip() for t in args.types.split(",") if t.strip()],
        "continue_run": args.continue_run or None,
        "force_rerun": [t.strip() for t in args.force_rerun.split(",") if t.strip()],
    }

    try:
        result = await run_batch(
            tasks=tasks,
            config=config,
            config_name=config_name,
            runs_root=runs_root,
            continue_run=(args.continue_run or None),
            force=force,
            concurrency=args.concurrency,
            task_timeout_s=args.task_timeout_s,
            pre_check=pre_check_mode,
            quiet_mcp=args.quiet_mcp,
            dotenv_path=args.dotenv_path,
            on_progress=on_progress,
            extra_metadata=extra_metadata,
        )
    except PreflightFailure as exc:
        print(f"REFUSING TO RUN: {exc.result.message}", file=sys.stderr)
        return 3
    except ArtifactCheckFailure as exc:
        for m in exc.messages:
            print(m)
        print("REFUSING TO RUN: collaborative artefacts missing on GitHub.", file=sys.stderr)
        return 4
    except FileNotFoundError as exc:
        print(f"{exc}", file=sys.stderr)
        return 5

    for msg in result.artefact_warnings:
        print(msg)
    _print_summary(result)
    return 0 if (fail_count(result) == 0 and timeout_count(result) == 0) else 1


def _make_status_writer(*, verbose: bool):
    """Return an ``on_progress`` callback that mirrors snapshots to
    ``<run_dir>/status.json``.

    Anchors the write on ``snap.run_dir`` so a ``--continue-run`` that
    resolves outside ``--runs-dir`` still lands status next to the
    traces.
    """
    def progress(snap: BatchProgress) -> None:
        out = snap.run_dir
        out.mkdir(parents=True, exist_ok=True)
        payload = {
            "run_id": snap.run_id,
            "updated_at": snap.updated_at.isoformat(),
            "total": snap.total,
            "in_progress": list(snap.in_progress),
            "counts": progress_counts(snap),
            "pending": snap.pending,
            "ok": list(snap.ok),
            "skip": list(snap.skip),
            "fail": list(snap.fail),
            "timeout": list(snap.timeout),
        }
        (out / "status.json").write_text(json.dumps(payload, indent=2))
        if verbose:
            print(
                f"  status: pending={snap.pending} "
                f"in_progress={len(snap.in_progress)} "
                f"ok={len(snap.ok)} skip={len(snap.skip)} "
                f"fail={len(snap.fail)} timeout={len(snap.timeout)}"
            )

    return progress


def _print_summary(result: BatchRunResult) -> None:
    print(
        f"\n==== SUMMARY ====\n"
        f"ok      : {ok_count(result)}\n"
        f"skip    : {skip_count(result)}\n"
        f"fail    : {fail_count(result)}\n"
        f"timeout : {timeout_count(result)}\n"
        f"run_dir : {result.run_dir}\n"
    )


if __name__ == "__main__":
    raise SystemExit(main())
