"""Tests for ``rpnr.tracing.load.load_run``.

We synthesize a minimal but realistic run directory on disk (``run.json``
plus a couple of ``traces/`` and a ``failures/`` sidecar) and check that
the rehydrated ``BatchRunResult`` matches what ``run_batch`` would have
returned.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from rpnr.tracing.load import load_run


def _write_run_dir(root: Path) -> Path:
    run_dir = root / "20260603T101010Z"
    (run_dir / "traces").mkdir(parents=True)
    (run_dir / "failures").mkdir(parents=True)

    # One ok task → real .jsonl trace.
    trace = run_dir / "traces" / "QWEN3__T01_R01_C01__20260603T101011Z.jsonl"
    trace.write_text(json.dumps({"kind": "run_header", "task_id": "T01_R01_C01"}) + "\n")

    # One failed task → .failed.json sidecar only.
    failed = run_dir / "failures" / "QWEN3__T05_R01_C01_A02__20260603T101012Z.failed.json"
    failed.write_text(json.dumps({
        "task_id": "T05_R01_C01_A02",
        "status": "fail",
        "exc_type": "RuntimeError",
        "exc_msg": "boom",
    }))

    # One timeout task → .failed.json sidecar only.
    timeout = run_dir / "failures" / "QWEN3__T07_R02_C03__20260603T101013Z.failed.json"
    timeout.write_text(json.dumps({"task_id": "T07_R02_C03", "status": "timeout"}))

    run_json = {
        "run_id": run_dir.name,
        "config_name": "QWEN3",
        "started_at": "2026-06-03T10:10:10+00:00",
        "finished_at": "2026-06-03T10:15:00+00:00",
        "eval_repo_git_sha": "deadbeef",
        "task_count": 3,
        "results": {"ok": 1, "fail": 1, "timeout": 1, "skip": 0},
        "failed_task_ids": ["T05_R01_C01_A02", "T07_R02_C03"],
        "artefact_warnings": ["sample warning"],
    }
    (run_dir / "run.json").write_text(json.dumps(run_json, indent=2))
    return run_dir


class LoadRunTests(unittest.TestCase):
    def test_rehydrates_basic_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = _write_run_dir(Path(tmp))
            result = load_run(run_dir)
        self.assertEqual(result.run_id, "20260603T101010Z")
        self.assertEqual(result.config_name, "QWEN3")
        self.assertEqual(result.artefact_warnings, ("sample warning",))
        self.assertEqual(result.started_at, datetime(2026, 6, 3, 10, 10, 10, tzinfo=timezone.utc))
        self.assertEqual(result.finished_at, datetime(2026, 6, 3, 10, 15, 0, tzinfo=timezone.utc))

    def test_classifies_task_statuses(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = _write_run_dir(Path(tmp))
            result = load_run(run_dir)
        by_id = {r.task_id: r for r in result.results}
        self.assertEqual(by_id["T01_R01_C01"].status, "ok")
        self.assertEqual(by_id["T05_R01_C01_A02"].status, "fail")
        self.assertEqual(by_id["T07_R02_C03"].status, "timeout")
        self.assertEqual(len(by_id), 3)

    def test_carries_trace_and_failure_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = _write_run_dir(Path(tmp))
            result = load_run(run_dir)
        by_id = {r.task_id: r for r in result.results}
        self.assertTrue(by_id["T01_R01_C01"].trace_path is not None)
        self.assertIsNone(by_id["T01_R01_C01"].failure_sidecar)
        self.assertIsNone(by_id["T05_R01_C01_A02"].trace_path)
        self.assertTrue(by_id["T05_R01_C01_A02"].failure_sidecar is not None)

    def test_raises_on_missing_run_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "noop").mkdir()
            with self.assertRaises(FileNotFoundError):
                load_run(Path(tmp) / "noop")


if __name__ == "__main__":
    unittest.main()
