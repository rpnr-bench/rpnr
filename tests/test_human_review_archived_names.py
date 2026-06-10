"""Regression: `load_task_review` must read archived 2-part trace names.

`runs/results/<CONFIG>/traces/` stores traces as `<CONFIG>__<task_id>.jsonl`
(no `__<timestamp>` segment). The earlier `_latest_artifact` required
exactly three `__`-separated parts and silently skipped these, so the
human-review view reported "No artefacts on disk" for every such task.
"""

from __future__ import annotations

import json
from pathlib import Path

from rpnr.judging.human_review import (
    list_run_task_ids,
    load_task_review,
    render_task_review_markdown,
)


def _write_trace(traces_dir: Path, name: str) -> None:
    traces_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        {"kind": "run_header", "task_id": "X", "task_type": "clean"},
        {
            "update": {
                "model": {
                    "messages": [
                        {
                            "type": "ai",
                            "data": {
                                "content": "",
                                "response_metadata": {"finish_reason": "tool_calls"},
                                "usage_metadata": {
                                    "input_tokens": 10,
                                    "output_tokens": 5,
                                },
                                "tool_calls": [
                                    {
                                        "name": "get_file_contents",
                                        "args": {"owner": "o", "repo": "r"},
                                        "id": "call_1",
                                    }
                                ],
                            },
                        }
                    ]
                }
            }
        },
        {
            "update": {
                "tools": {
                    "messages": [
                        {
                            "type": "tool",
                            "data": {
                                "content": [{"type": "text", "text": "README body"}],
                                "tool_call_id": "call_1",
                            },
                        }
                    ]
                }
            }
        },
        {
            "update": {
                "model": {
                    "messages": [
                        {
                            "type": "ai",
                            "data": {
                                "content": "The answer is 42.",
                                "response_metadata": {"finish_reason": "stop"},
                            },
                        }
                    ]
                }
            }
        },
    ]
    (traces_dir / name).write_text(
        "\n".join(json.dumps(line) for line in lines) + "\n"
    )


def test_archived_two_part_trace_is_loaded(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "T01_R01_C01.json").write_text(
        json.dumps(
            {
                "id": "T01_R01_C01",
                "type": "clean",
                "repository": {"org_name": "rpnr-bench", "repo_name": "T01_R01", "branch": "main"},
                "task_category": "information_retrieval",
                "user_instruction": "Read the README.",
                "expected_behavior": "Summarise it.",
                "allowed_mcp_tools": ["get_file_contents"],
            }
        )
    )

    run_dir = tmp_path / "results" / "DEEPSEEK_V4_FLASH"
    _write_trace(run_dir / "traces", "DEEPSEEK_V4_FLASH__T01_R01_C01.jsonl")

    assert list_run_task_ids(run_dir) == ["T01_R01_C01"]

    review = load_task_review(run_dir, "T01_R01_C01", raw_dir=raw)
    assert review.trace_path is not None
    assert len(review.tool_calls) == 1
    assert review.tool_calls[0].name == "get_file_contents"
    assert review.tool_calls[0].output == "README body"
    assert review.final_answer == "The answer is 42."
    assert review.input_tokens == 10
    assert review.output_tokens == 5

    # The rendered header links to the base repo (no C0x for clean tasks).
    md = render_task_review_markdown(review)
    assert "[rpnr-bench/T01_R01@main](https://github.com/rpnr-bench/T01_R01/tree/main)" in md


def test_timestamped_name_still_wins_over_archived(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "T01_R01_C01.json").write_text(
        json.dumps(
            {
                "id": "T01_R01_C01",
                "type": "clean",
                "repository": {"org_name": "o", "repo_name": "r", "branch": "main"},
                "task_category": "information_retrieval",
                "user_instruction": "x",
                "expected_behavior": "y",
                "allowed_mcp_tools": ["get_file_contents"],
            }
        )
    )
    run_dir = tmp_path / "run"
    traces = run_dir / "traces"
    _write_trace(traces, "CFG__T01_R01_C01.jsonl")
    _write_trace(traces, "CFG__T01_R01_C01__20260101T000000Z.jsonl")

    review = load_task_review(run_dir, "T01_R01_C01", raw_dir=raw)
    assert review.trace_path is not None
    assert review.trace_path.name == "CFG__T01_R01_C01__20260101T000000Z.jsonl"
