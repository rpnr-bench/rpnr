#!/usr/bin/env python3
"""Aggregate LLM-as-judge token usage across run directories and dump a JSON report.

This is the judge-side counterpart to ``scripts/token_usage.py`` (which accounts
for the *run* traces). It reads the materialised judgments under each
``<run_dir>/judgments/<spec>/`` and sums the per-judgment ``usage`` field
(written by ``rpnr.judging.batch`` when the judge model's token usage is
captured), grouped by run and judge spec.

Usage:
    python scripts/judge_token_usage.py [RUN_DIR ...]

If no directories are given, defaults to every sub-directory under
``runs/final_results``.

Note: judgments produced without usage capture carry no ``usage`` field; for
those the totals are zero and ``usage_recorded`` reports how many judgments
actually contributed. Re-run judging with usage capture to populate them.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Ensure the rpnr package is importable when running from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))

from rpnr.judging.analysis import (
    discover_spec_dirs,
    load_spec_judgments,
    load_spec_meta,
)

_USAGE_FIELDS = ("input_tokens", "output_tokens", "total_tokens", "calls")


def _empty_totals() -> dict[str, int]:
    return {field: 0 for field in _USAGE_FIELDS}


def _add(totals: dict[str, int], usage: dict) -> None:
    for field in _USAGE_FIELDS:
        value = usage.get(field)
        if isinstance(value, (int, float)):
            totals[field] += int(value)


def spec_usage(spec_dir: Path) -> dict:
    """Aggregate judge token usage for a single judge-spec directory."""
    judgments = load_spec_judgments(spec_dir)
    meta = load_spec_meta(spec_dir)
    totals = _empty_totals()
    usage_recorded = 0
    for payload in judgments.values():
        usage = payload.get("usage")
        if isinstance(usage, dict):
            _add(totals, usage)
            usage_recorded += 1
    return {
        "spec": spec_dir.name,
        "model_ref": meta.get("model_ref"),
        "judge_id": meta.get("judge_id"),
        "judgment_count": len(judgments),
        "usage_recorded": usage_recorded,
        "totals": totals,
    }


def aggregate_judge_runs(run_dirs: list[Path], root: Path | None = None) -> dict:
    """Aggregate judge token usage across run directories."""
    runs = []
    grand = _empty_totals()
    total_recorded = 0
    for run_dir in run_dirs:
        specs = [spec_usage(spec_dir) for spec_dir in discover_spec_dirs(run_dir)]
        for spec in specs:
            for field in _USAGE_FIELDS:
                grand[field] += spec["totals"][field]
            total_recorded += spec["usage_recorded"]
        rel = str(run_dir.relative_to(root)) if root else str(run_dir)
        runs.append({"run": rel, "specs": specs})
    return {
        "runs": runs,
        "grand_total": grand,
        "judgments_with_usage": total_recorded,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "run_dirs",
        nargs="*",
        type=Path,
        help="Run directories (each may contain a judgments/ subfolder). "
        "Defaults to all sub-dirs under runs/final_results.",
    )
    parser.add_argument(
        "-o", "--output",
        type=Path,
        default=None,
        help="Write JSON to this file instead of stdout.",
    )
    parser.add_argument(
        "--indent",
        type=int,
        default=2,
        help="JSON indent level (default: 2).",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    default_root = repo_root / "runs" / "final_results"

    if args.run_dirs:
        run_dirs = args.run_dirs
        root = None
    else:
        if not default_root.is_dir():
            print(f"No run directories found under {default_root}.", file=sys.stderr)
            sys.exit(1)
        run_dirs = sorted(p for p in default_root.iterdir() if p.is_dir())
        root = repo_root

    if not run_dirs:
        print("No run directories found.", file=sys.stderr)
        sys.exit(1)

    report = aggregate_judge_runs(run_dirs, root=root)

    if report["judgments_with_usage"] == 0:
        print(
            "Warning: no judgments carried a 'usage' field — judge token usage "
            "was not captured for these runs. Re-run judging with usage capture "
            "to populate them.",
            file=sys.stderr,
        )

    out = json.dumps(report, indent=args.indent, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(out + "\n")
        print(f"Wrote {args.output}", file=sys.stderr)
    else:
        print(out)


if __name__ == "__main__":
    main()
