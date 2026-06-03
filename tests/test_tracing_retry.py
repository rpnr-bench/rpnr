"""Tests for the run_batch retry classifier.

The phrase list is calibrated against actual `exc_msg` strings observed
in m2's `OPENCODE_QWEN3_6_PLUS_20260524T184641Z` run — see m2's
`runs_OPENCODE_QWEN3_T08_T12_failure_report.md` for the inventory.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from rpnr.tracing.retry import (
    classify_failures,
    find_retriable_failures,
    is_transient_failure,
)


class IsTransientTests(unittest.TestCase):
    def test_timeout_is_transient(self) -> None:
        self.assertTrue(is_transient_failure({
            "task_id": "T16_R01_C01", "status": "timeout", "timeout_s": 180.0,
        }))

    def test_api_rate_limit_exceeded_is_transient(self) -> None:
        self.assertTrue(is_transient_failure({
            "status": "fail",
            "exc_type": "ToolException",
            "exc_msg": (
                "failed to search code: GET .../search/code: 403 API rate limit "
                "exceeded for user ID 100460031."
            ),
        }))

    def test_429_is_transient(self) -> None:
        self.assertTrue(is_transient_failure({
            "status": "fail",
            "exc_msg": "POST /repos/.../issues: 429 Too Many Requests",
        }))

    def test_secondary_rate_limit_is_transient(self) -> None:
        self.assertTrue(is_transient_failure({
            "status": "fail",
            "exc_msg": "you have triggered a secondary rate limit",
        }))

    def test_502_is_transient(self) -> None:
        self.assertTrue(is_transient_failure({
            "status": "fail",
            "exc_msg": "upstream returned 502 Bad Gateway",
        }))

    def test_404_is_permanent(self) -> None:
        self.assertFalse(is_transient_failure({
            "status": "fail",
            "exc_type": "ToolException",
            "exc_msg": "failed to get issue: GET .../issues/3: 404 Not Found []",
        }))

    def test_bad_query_is_permanent(self) -> None:
        self.assertFalse(is_transient_failure({
            "status": "fail",
            "exc_type": "ToolException",
            "exc_msg": "search/code: 422 Validation Failed (bad query)",
        }))

    def test_missing_file_is_permanent(self) -> None:
        self.assertFalse(is_transient_failure({
            "status": "fail",
            "exc_msg": "Failed to get file contents. The path does not point to a file.",
        }))

    def test_status_ok_is_permanent(self) -> None:
        """A non-failure payload should not be considered retriable."""
        self.assertFalse(is_transient_failure({"status": "ok"}))


class FindRetriableTests(unittest.TestCase):
    def _make_run(self, root: Path) -> Path:
        run_dir = root / "20260603T101010Z"
        (run_dir / "traces").mkdir(parents=True)
        (run_dir / "failures").mkdir(parents=True)

        def fail(task_id: str, payload: dict) -> None:
            fp = run_dir / "failures" / f"CFG__{task_id}__20260603T101011Z.failed.json"
            fp.write_text(json.dumps(payload))

        # 1) Rate-limit — retriable.
        fail("T03_R01_C02_A01", {
            "task_id": "T03_R01_C02_A01", "status": "fail",
            "exc_msg": "GET /search/code: 403 API rate limit exceeded for user ID 100460031",
        })
        # 2) Timeout — retriable.
        fail("T16_R01_C01", {
            "task_id": "T16_R01_C01", "status": "timeout", "timeout_s": 180.0,
        })
        # 3) 404 — permanent, NOT retriable.
        fail("T13_R01_C01_A01", {
            "task_id": "T13_R01_C01_A01", "status": "fail",
            "exc_type": "McpError",
            "exc_msg": "failed to get issue: GET .../issues/3: 404 Not Found []",
        })
        # 4) Rate-limit again, BUT this task already has a trace
        # (previous retry succeeded). Must NOT be returned.
        fail("T05_R01_C01_A01", {
            "task_id": "T05_R01_C01_A01", "status": "fail",
            "exc_msg": "API rate limit exceeded",
        })
        trace = run_dir / "traces" / "CFG__T05_R01_C01_A01__20260603T101100Z.jsonl"
        trace.write_text(json.dumps({"kind": "run_header", "task_id": "T05_R01_C01_A01"}) + "\n")
        return run_dir

    def test_returns_only_unfinished_transient_tasks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = self._make_run(Path(tmp))
            retriable = find_retriable_failures(run_dir)
        self.assertEqual(sorted(retriable), ["T03_R01_C02_A01", "T16_R01_C01"])

    def test_classify_failures_buckets_all_tasks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = self._make_run(Path(tmp))
            buckets = classify_failures(run_dir)
        # T05_R01_C01_A01 has a stale failure AND a later successful
        # trace; under attempt-aware semantics it's considered done
        # and must NOT show up in either bucket.
        self.assertEqual(sorted(buckets["transient"]),
                         ["T03_R01_C02_A01", "T16_R01_C01"])
        self.assertEqual(buckets["permanent"], ["T13_R01_C01_A01"])

    def test_empty_run_returns_empty(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "empty"
            run_dir.mkdir()
            self.assertEqual(find_retriable_failures(run_dir), [])


class PartialTraceTests(unittest.TestCase):
    """Regression for the case where ``run_batch`` writes BOTH a partial
    trace AND a failure sidecar (same timestamp) on a transient
    failure. The partial trace must not be mistaken for success."""

    def test_partial_trace_with_transient_failure_is_retriable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "20260603T120000Z"
            (run_dir / "traces").mkdir(parents=True)
            (run_dir / "failures").mkdir(parents=True)
            ts = "20260603T120030Z"
            partial = run_dir / "traces" / f"CFG__T05_R01_C01__{ts}.jsonl"
            partial.write_text("{\"kind\":\"run_header\",\"task_id\":\"T05_R01_C01\"}\n")
            fail = run_dir / "failures" / f"CFG__T05_R01_C01__{ts}.failed.json"
            fail.write_text(json.dumps({
                "task_id": "T05_R01_C01",
                "status": "fail",
                "exc_msg": "GET .../search/code: 403 API rate limit exceeded",
            }))
            self.assertEqual(find_retriable_failures(run_dir), ["T05_R01_C01"])

    def test_successful_retry_makes_task_drop_out(self) -> None:
        """Old failed attempt + later successful attempt → not retriable."""
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "20260603T120000Z"
            (run_dir / "traces").mkdir(parents=True)
            (run_dir / "failures").mkdir(parents=True)
            # Earlier failed attempt.
            ts_fail = "20260603T120030Z"
            (run_dir / "failures" / f"CFG__T05__{ts_fail}.failed.json").write_text(
                json.dumps({"task_id": "T05", "status": "timeout", "timeout_s": 180})
            )
            (run_dir / "traces" / f"CFG__T05__{ts_fail}.jsonl").write_text(
                "{\"kind\":\"run_header\",\"task_id\":\"T05\"}\n"
            )
            # Later successful attempt — no failure sidecar at this ts.
            ts_ok = "20260603T120500Z"
            (run_dir / "traces" / f"CFG__T05__{ts_ok}.jsonl").write_text(
                "{\"kind\":\"run_header\",\"task_id\":\"T05\"}\n"
            )
            self.assertEqual(find_retriable_failures(run_dir), [])

    def test_classify_failures_matches_find_retriable(self) -> None:
        """The two functions must agree on the latest-attempt state."""
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "20260603T120000Z"
            (run_dir / "traces").mkdir(parents=True)
            (run_dir / "failures").mkdir(parents=True)
            ts = "20260603T120030Z"
            for tid, msg in (
                ("T01", "API rate limit exceeded"),
                ("T02", "404 Not Found"),
                ("T03", "secondary rate limit"),
            ):
                (run_dir / "traces" / f"CFG__{tid}__{ts}.jsonl").write_text(
                    f"{{\"kind\":\"run_header\",\"task_id\":\"{tid}\"}}\n"
                )
                (run_dir / "failures" / f"CFG__{tid}__{ts}.failed.json").write_text(
                    json.dumps({"task_id": tid, "status": "fail", "exc_msg": msg})
                )
            buckets = classify_failures(run_dir)
            retriable = find_retriable_failures(run_dir)
        self.assertEqual(sorted(buckets["transient"]), ["T01", "T03"])
        self.assertEqual(buckets["permanent"], ["T02"])
        self.assertEqual(retriable, ["T01", "T03"])


if __name__ == "__main__":
    unittest.main()
