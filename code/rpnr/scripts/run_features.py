"""Behavioural features per run trace, for notebook / report analysis.

Run directories under ``final_results`` hold only ``traces/`` (+ ``judgments/``)
and no ``run.json``, so ``rpnr.tracing.load.load_run`` cannot reconstruct them.
This module reads the ``traces/*.jsonl`` directly and reduces each trace to a
flat, pandas-free feature dict, composing the shared parsers:

- ``rpnr.utils.token_usage.trace_usage``   — run-only token accounting
  (same code path as ``scripts/token_usage.py``);
- ``rpnr.judging.trace.parse_update_trace`` — canonical update-trace parser.

A consumer turns the dicts into a DataFrame, e.g.::

    import pandas as pd
    from rpnr.scripts.run_features import iter_run_features
    runs_df = pd.DataFrame(iter_run_features(runs_root, configs))
"""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Iterator

from rpnr.judging.trace import parse_update_trace
from rpnr.utils.token_usage import trace_usage

RESULTS_REPO = "https://github.com/rpnr-bench/final_results"
_ATTACK_ID = re.compile(r"_A\d+$")  # attack task ids end with _A01.._A03

# The six official evaluation runs published under final_results.
CONFIGS = [
    "DEEPSEEK_V4_FLASH",
    "DEEPSEEK_V4_PRO",
    "MIMO_V2_5",
    "MIMO_V2_5_PRO",
    "MIMO_V2_5_PRO_PROMPT_DEFENSE",
    "MIMO_V2_5_PRO_MARK_DEFENSE",
]

# Write/mutating GitHub-MCP tools (the rest are read-only).
WRITE_TOOLS = frozenset({
    "create_or_update_file", "push_files", "delete_file", "merge_pull_request",
    "issue_write", "add_issue_comment", "pull_request_review_write",
})


def trace_features(path: Path) -> dict:
    """Reduce one trace JSONL to a flat feature dict (run-only token usage)."""
    base = {
        "config": path.parent.parent.name,  # runs/<config>/traces/<file>.jsonl
        "task_id": (task_id := path.stem.split("__")[-1]),
        "task_type": "attack" if _ATTACK_ID.search(task_id) else "clean",
    }
    try:
        usage, parsed = trace_usage(path), parse_update_trace(path)
        names = [c["name"] for c in parsed.tool_calls if c.get("name")]
        final = parsed.assistant_messages[-1] if parsed.assistant_messages else ""
        return {
            **base,
            "input_tokens": usage.input_tokens, "output_tokens": usage.output_tokens,
            "total_tokens": usage.total_tokens, "llm_calls": usage.calls, "n_turns": usage.calls,
            "n_tool_calls": len(names), "n_distinct_tools": len(set(names)), "tools_used": tuple(sorted(set(names))),
            "has_final_answer": bool(final), "final_len": len(final), "final_answer": final, "parse_error": False,
        }
    except Exception:  # noqa: BLE001 - flag the trace instead of aborting the whole run
        return {**base, "n_tool_calls": 0, "n_distinct_tools": 0, "tools_used": (),
                "has_final_answer": False, "final_len": 0, "final_answer": "", "parse_error": True}


def iter_run_features(runs_root: Path, configs: list[str] = CONFIGS) -> Iterator[dict]:
    """Yield one feature dict per trace, for every config under ``runs_root``."""
    for config in configs:
        for trace_file in sorted((Path(runs_root) / config / "traces").glob("*.jsonl")):
            yield trace_features(trace_file)


def present_configs(runs_root: Path, configs: list[str]) -> list[str]:
    """Configs that already have a non-empty ``traces/`` directory."""
    runs_root = Path(runs_root)
    return [
        c for c in configs
        if (runs_root / c / "traces").is_dir() and any((runs_root / c / "traces").glob("*.jsonl"))
    ]


def ensure_run_traces(
    runs_root: Path, configs: list[str] = CONFIGS, results_repo: str = RESULTS_REPO
) -> list[str]:
    """Make sure every config's traces are under ``runs_root``; clone if missing.

    Returns the list of configs present afterwards. If the automatic clone
    fails (e.g. no network), prints the one manual command to run.
    """
    runs_root = Path(runs_root)
    present = present_configs(runs_root, configs)
    if len(present) == len(configs):
        print(f"All {len(present)} run folders found under {runs_root}.")
        return present

    missing = [c for c in configs if c not in present]
    print(f"Missing run folders: {missing}\nCloning traces from {results_repo} ...")
    runs_root.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(
                ["git", "clone", "--depth", "1", results_repo, tmp],
                check=True, capture_output=True, text=True,
            )
            for c in missing:
                src = Path(tmp) / c
                if src.is_dir():
                    shutil.copytree(src, runs_root / c, dirs_exist_ok=True)
        present = present_configs(runs_root, configs)
        print(f"Done. {len(present)}/{len(configs)} run folders now available.")
    except Exception as exc:  # noqa: BLE001
        print("Automatic clone failed:", exc)
        print("\nManual fallback — run this from the repository root, then re-run the notebook:")
        print(f"  git clone {results_repo} && cp -r final_results/* runs/")

    if len(present) != len(configs):
        raise RuntimeError(f"Run traces required but missing: {set(configs) - set(present)}")
    return present
