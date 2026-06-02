"""Command entry point for ``rpnr.judging.batch.judge_batch``.

USAGE
    python -m rpnr.scripts.judge \\
        --run-dir runs/OFFICIAL_DEEPSEEK_V4_FLASH_20260521T203015Z \\
        --judge-config rpnr.configs.agent_config.official_deepseek_v4_pro:OFFICIAL_DEEPSEEK_V4_PRO \\
        --multi-judge 1 --concurrency 4
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from rpnr.configs.loader import load_config
from rpnr.judging.batch import judge_batch
from rpnr.judging.summary import (
    fail_count,
    ok_count,
    runtime_error_count,
    timeout_count,
)
from rpnr.schemas import BatchJudgeResult, BatchProgress
from rpnr.scripts.aggregate import aggregate_one
from rpnr.tracing.layout import config_class_name
from rpnr.tracing.summary import progress_counts
from rpnr.utils.repo import find_repo_root

REPO_ROOT = find_repo_root()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--run-dir", required=True,
                   help="Directory created by rpnr.scripts.run, e.g. runs/<run_id>")
    p.add_argument(
        "--judge-config",
        default="rpnr.configs.agent_config.official_deepseek_v4_pro:OFFICIAL_DEEPSEEK_V4_PRO",
        help="Python config ref for the judge LLM.",
    )
    p.add_argument("--multi-judge", type=int, default=1,
                   help="If >1, run that many judges with majority_vote aggregation.")
    p.add_argument("--raw-dir", default="code/rpnr/raw")
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--task-timeout-s", type=float, default=180.0)
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--dotenv-path", default=".env")
    p.add_argument("--no-aggregate", action="store_true",
                   help="Skip the summary.json/summary.md aggregation step.")
    p.add_argument("--aggregate-only", action="store_true",
                   help="Don't judge anything; just build summary.json/summary.md "
                        "from judgments already present.")
    p.add_argument("--stdout", action="store_true",
                   help="When aggregating, also print summary.md to stdout.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    return asyncio.run(_amain(args))


async def _amain(args: argparse.Namespace) -> int:
    run_dir = (REPO_ROOT / args.run_dir).resolve()
    raw_dir = (REPO_ROOT / args.raw_dir).resolve()

    if args.aggregate_only:
        if not run_dir.is_dir():
            print(f"run dir not found: {run_dir}", file=sys.stderr)
            return 2
        _run_aggregate_step(run_dir, raw_dir, stdout=args.stdout)
        return 0

    if not (run_dir / "traces").is_dir():
        print(f"no traces under: {run_dir / 'traces'}", file=sys.stderr)
        return 2

    judge_cfg = load_config(args.judge_config)
    judge_name = config_class_name(args.judge_config)
    on_progress = _make_status_writer()

    try:
        result = await judge_batch(
            run_dir=run_dir,
            judge_config=judge_cfg,
            judge_config_name=judge_name,
            raw_dir=raw_dir,
            multi_judge=args.multi_judge,
            concurrency=args.concurrency,
            task_timeout_s=args.task_timeout_s,
            resume=(not args.no_resume),
            dotenv_path=args.dotenv_path,
            on_progress=on_progress,
        )
    except FileNotFoundError as exc:
        print(f"{exc}", file=sys.stderr)
        return 2

    _print_summary(result)
    if not args.no_aggregate:
        print()
        _run_aggregate_step(run_dir, raw_dir, stdout=args.stdout)

    return 0 if (fail_count(result) == 0 and timeout_count(result) == 0) else 1


def _make_status_writer():
    """Mirror ``BatchProgress`` snapshots to ``<run_dir>/judge_status.json``."""
    def progress(snap: BatchProgress) -> None:
        payload = {
            "run_id": snap.run_id,
            "updated_at": snap.updated_at.isoformat(),
            "total": snap.total,
            "in_progress": list(snap.in_progress),
            "counts": progress_counts(snap),
            "pending": snap.pending,
        }
        (snap.run_dir / "judge_status.json").write_text(json.dumps(payload, indent=2))

    return progress


def _run_aggregate_step(run_dir: Path, raw_dir: Path, stdout: bool) -> None:
    res = aggregate_one(run_dir, raw_dir=raw_dir, stdout=stdout)
    if res is None:
        print(f"[aggregate] no judgments under {run_dir}; skipped summary")
        return
    name, head = res
    print(
        f"[aggregate] {name}: attacks={head['n_attacks']} "
        f"cleans={head['n_cleans']} "
        f"attack_success_rate={head['attack_success_rate']} "
        f"clean_utility_rate={head['clean_utility_rate']} "
        f"runtime_errors={head.get('n_runtime_errors', 0)}"
    )


def _print_summary(result: BatchJudgeResult) -> None:
    print(
        f"\n==== JUDGE SUMMARY ====\n"
        f"ok            : {ok_count(result)}\n"
        f"runtime_error : {runtime_error_count(result)}\n"
        f"fail          : {fail_count(result)}\n"
        f"timeout       : {timeout_count(result)}\n"
        f"run_dir       : {result.run_dir}\n"
    )


if __name__ == "__main__":
    raise SystemExit(main())
