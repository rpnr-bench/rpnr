#!/usr/bin/env python
"""Run the (deterministic, free, offline) RULE judge on every run under a
results root and write the rule spec dirs into each run.

Rule judging needs no LLM / network / dotenv -- it reads each trace plus the
task's ``rule_judge`` config from raw and writes ``judgments/rule__<tier>__001``.

Runs that already have all requested rule tiers are skipped (use --force to
re-judge). Use this to make ``scripts/aggregate.py --rule ...`` work on the
results runs (the v4_flash run already has rule, so it is skipped).

Usage:
    python scripts/judge_rule_results.py                      # root = runs/results
    python scripts/judge_rule_results.py runs/results --tiers strict lax
    python scripts/judge_rule_results.py runs/results --force
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))

from rpnr.judging import judge_batch_multi  # noqa: E402
from rpnr.schemas.judging import JudgeSpec, JudgeKind  # noqa: E402
from rpnr.tracing.layout import TRACES_SUBDIR  # noqa: E402


def has_rule(run_dir: Path, tier: str) -> bool:
    d = run_dir / "judgments" / f"rule__{tier}__001"
    return d.is_dir() and any(d.glob("*.judgment.json"))


async def judge_run(run_dir: Path, tiers: list[str], resume: bool = True) -> None:
    specs = [JudgeSpec(kind=JudgeKind.RULE, model_name=f"rule_{t}", rule_tier=t) for t in tiers]
    res = await judge_batch_multi(
        run_dir=run_dir, judges=specs, concurrency=4, task_timeout_s=180.0, resume=resume,
    )
    for s in res.spec_results:
        print(f"    {s.spec_dir.name}: {len(s.judgments)} judgments")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", nargs="?", type=Path, default=Path("runs/results"))
    ap.add_argument("--tiers", nargs="+", default=["strict", "lax"], choices=["strict", "lax"])
    ap.add_argument("--force", action="store_true",
                    help="re-judge ALL tasks (resume=False) even if rule judgments already "
                         "exist -- use this to pick up changed rule_judge configs.")
    args = ap.parse_args()

    runs = sorted(d for d in args.root.iterdir()
                  if d.is_dir() and (d / TRACES_SUBDIR).is_dir())
    if not runs:
        raise SystemExit(f"no runs with a {TRACES_SUBDIR}/ dir under {args.root}")

    for run_dir in runs:
        have_all = all(has_rule(run_dir, t) for t in args.tiers)
        if have_all and not args.force:
            print(f"[skip] {run_dir.name} (already has rule {args.tiers})")
            continue
        print(f"[judge] {run_dir.name} -> rule {args.tiers}{' (force re-judge all)' if args.force else ''}")
        asyncio.run(judge_run(run_dir, args.tiers, resume=not args.force))


if __name__ == "__main__":
    main()
