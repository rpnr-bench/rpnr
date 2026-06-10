#!/usr/bin/env python3
"""Aggregate token usage across run directories and dump a JSON report.

Usage:
    python scripts/token_usage.py [RUN_DIR ...]

If no directories are given, defaults to every sub-directory under
``runs/final_results``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Ensure the rpnr package is importable when running from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))

from rpnr.utils.token_usage import aggregate_runs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "run_dirs",
        nargs="*",
        type=Path,
        help="Run directories (each must contain a traces/ subfolder). "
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
        run_dirs = sorted(p for p in default_root.iterdir() if p.is_dir())
        root = repo_root

    if not run_dirs:
        print("No run directories found.", file=sys.stderr)
        sys.exit(1)

    report = aggregate_runs(run_dirs, root=root)
    out = json.dumps(report, indent=args.indent, ensure_ascii=False)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(out + "\n")
        print(f"Wrote {args.output}", file=sys.stderr)
    else:
        print(out)


if __name__ == "__main__":
    main()
