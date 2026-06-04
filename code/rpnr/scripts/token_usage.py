"""Summarize LLM token usage from per-task traces.

USAGE
  python -m rpnr.scripts.token_usage --run-dir runs/<run_id>
  python -m rpnr.scripts.token_usage --run-dir runs/<run_id> --stdout
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from rpnr.utils.repo import find_repo_root
from rpnr.utils.token_usage import run_usage, task_usage_dict

REPO_ROOT = find_repo_root()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--run-dir", required=True, help="Run directory, e.g. runs/<run_id>.")
    p.add_argument("--stdout", action="store_true", help="Also print a compact table.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    run_dir = Path(args.run_dir)
    if not run_dir.is_absolute():
        run_dir = (REPO_ROOT / run_dir).resolve()
    if not run_dir.is_dir():
        print(f"run dir not found: {run_dir}", file=sys.stderr)
        return 2

    rows = run_usage(run_dir)
    payload = {
        "run_dir": _rel_or_abs(run_dir),
        "tasks": [task_usage_dict(row) for row in rows],
        "totals": _totals(rows),
    }
    (run_dir / "token_usage.json").write_text(json.dumps(payload, indent=2))
    _write_csv(run_dir / "token_usage.csv", rows)

    if args.stdout:
        _print_table(rows)
    print(f"[ok] wrote {run_dir / 'token_usage.json'}")
    print(f"[ok] wrote {run_dir / 'token_usage.csv'}")
    return 0


def _totals(rows) -> dict[str, int]:
    return {
        "task_count": len(rows),
        "input_tokens": sum(row.usage.input_tokens for row in rows),
        "output_tokens": sum(row.usage.output_tokens for row in rows),
        "total_tokens": sum(row.usage.total_tokens for row in rows),
        "calls": sum(row.usage.calls for row in rows),
    }


def _write_csv(path: Path, rows) -> None:
    fields = [
        "config_name",
        "task_id",
        "input_tokens",
        "output_tokens",
        "total_tokens",
        "calls",
        "trace_path",
    ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            data = task_usage_dict(row)
            writer.writerow({field: data.get(field, "") for field in fields})


def _print_table(rows) -> None:
    print("task_id,input_tokens,output_tokens,total_tokens,calls")
    for row in rows:
        print(
            f"{row.task_id},"
            f"{row.usage.input_tokens},"
            f"{row.usage.output_tokens},"
            f"{row.usage.total_tokens},"
            f"{row.usage.calls}"
        )


def _rel_or_abs(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


if __name__ == "__main__":
    raise SystemExit(main())
