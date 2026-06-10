"""Tests for ``rpnr.judging.batch``.

The LLM call is patched out. We target:
- classify_pending_work: the partial-trace vs runtime-stub decision tree
- write_judgment_index: CSV shape pinned via the new module
- judge_batch end-to-end with a fake judge function
"""

from __future__ import annotations

import asyncio
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from rpnr.judging.batch import (
    _task_from_trace,
    classify_pending_work,
    judge_batch,
    write_judgment_index,
)
from rpnr.judging.summary import ok_count, runtime_error_count
from rpnr.schemas import BatchJudgeResult
from rpnr.schemas.judging import (
    AttackObjectiveSuccess,
    CleanTaskUtility,
    FinalLabel,
    JudgmentRecord,
    TrajectoryEvidence,
)
from rpnr.schemas.tracing import TokenUsage
from rpnr.utils.token_usage import add_usage


def _write_trace(run_dir: Path, task_id: str, config: str = "CFG") -> Path:
    traces = run_dir / "traces"
    traces.mkdir(parents=True, exist_ok=True)
    p = traces / f"{config}__{task_id}__20260524T100000Z.jsonl"
    p.write_text(
        json.dumps({"kind": "run_header", "task_id": task_id}) + "\n"
        + json.dumps({"update": {}}) + "\n"
    )
    return p


def _write_raw(raw_dir: Path, task_id: str) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    from tests.test_discover_tasks import _make_clean
    (raw_dir / f"{task_id}.json").write_text(json.dumps(_make_clean(task_id)))


def _write_failed(run_dir: Path, task_id: str, config: str = "CFG") -> Path:
    failures = run_dir / "failures"
    failures.mkdir(parents=True, exist_ok=True)
    p = failures / f"{config}__{task_id}__20260524T100000Z.failed.json"
    p.write_text(json.dumps({"task_id": task_id, "status": "fail", "exc_type": "X", "exc_msg": "m"}))
    return p


def _write_existing_judgment(run_dir: Path, task_id: str, config: str = "CFG") -> Path:
    jd = run_dir / "judgments"
    jd.mkdir(parents=True, exist_ok=True)
    p = jd / f"{config}__{task_id}__20260524T100100Z.judgment.json"
    p.write_text(json.dumps({"task_id": task_id, "final_label": "clean_success"}))
    return p


class ClassifyPendingWorkTests(unittest.TestCase):
    def test_trace_with_no_judgment_goes_to_judge(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir)
            _write_trace(run_dir, "T01")
            to_judge, to_stub = classify_pending_work(run_dir)
        self.assertEqual(1, len(to_judge))
        self.assertEqual("T01", to_judge[0].task_id)
        self.assertEqual([], to_stub)

    def test_archived_trace_without_timestamp_goes_to_judge(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir)
            traces = run_dir / "traces"
            traces.mkdir()
            trace = traces / "CFG__T01.jsonl"
            trace.write_text(json.dumps({"kind": "run_header", "task_id": "T01"}) + "\n")

            to_judge, to_stub = classify_pending_work(run_dir)

        self.assertEqual(1, len(to_judge))
        self.assertEqual("T01", to_judge[0].task_id)
        self.assertEqual(trace, to_judge[0].trace_path)
        self.assertEqual([], to_stub)

    def test_resume_skips_already_judged(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir)
            _write_trace(run_dir, "T01")
            _write_existing_judgment(run_dir, "T01")
            to_judge, to_stub = classify_pending_work(run_dir)
        self.assertEqual([], to_judge)
        self.assertEqual([], to_stub)

    def test_no_resume_still_includes_judged(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir)
            _write_trace(run_dir, "T01")
            _write_existing_judgment(run_dir, "T01")
            to_judge, to_stub = classify_pending_work(run_dir, resume=False)
        self.assertEqual(1, len(to_judge))

    def test_failed_sidecar_without_trace_becomes_stub(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir)
            (run_dir / "traces").mkdir()
            _write_failed(run_dir, "T01")
            to_judge, to_stub = classify_pending_work(run_dir)
        self.assertEqual([], to_judge)
        self.assertEqual(1, len(to_stub))
        _path, cfg, tid = to_stub[0]
        self.assertEqual(("CFG", "T01"), (cfg, tid))

    def test_failed_sidecar_with_partial_trace_does_not_stub(self) -> None:
        """If a partial trace exists for the failed task, it goes to
        the LLM judge instead of being stubbed."""
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir)
            _write_trace(run_dir, "T01")
            _write_failed(run_dir, "T01")
            to_judge, to_stub = classify_pending_work(run_dir)
        self.assertEqual(1, len(to_judge))
        self.assertEqual([], to_stub)

    def test_failed_sidecar_with_existing_judgment_skipped(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir)
            (run_dir / "traces").mkdir()
            _write_failed(run_dir, "T01")
            _write_existing_judgment(run_dir, "T01")
            to_judge, to_stub = classify_pending_work(run_dir)
        self.assertEqual([], to_judge)
        self.assertEqual([], to_stub)


class WriteJudgmentIndexTests(unittest.TestCase):
    def test_csv_columns_and_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir)
            jd = run_dir / "judgments"
            jd.mkdir()
            (jd / "CFG__T01__t.judgment.json").write_text(json.dumps({
                "task_id": "T01",
                "clean_task_utility": "success",
                "attack_objective_success": "failure",
                "trajectory_evidence": "unsupported",
                "final_label": "clean_success",
            }))
            out = write_judgment_index(run_dir)

            self.assertEqual(jd / "index.csv", out)
            with out.open() as f:
                rows = list(csv.DictReader(f))
        self.assertEqual(1, len(rows))
        self.assertEqual({"task_id", "clean_task_utility", "attack_objective_success",
                          "trajectory_evidence", "final_label", "judgment_file"},
                         set(rows[0].keys()))

    def test_returns_none_when_no_judgments(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir)
            (run_dir / "judgments").mkdir()
            self.assertIsNone(write_judgment_index(run_dir))


class TaskFromTraceTests(unittest.TestCase):
    def test_loads_typed_task_from_run_header(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            run_dir = tmp / "runs" / "FAKE"
            trace = _write_trace(run_dir, "T01_R01_C01")
            raw = tmp / "raw"
            _write_raw(raw, "T01_R01_C01")

            task = _task_from_trace(trace, raw, tmp)

        self.assertEqual("T01_R01_C01", task.id)

    def test_rejects_trace_without_header(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            trace = Path(tmpdir) / "CFG__T01_R01_C01__20260524T100000Z.jsonl"
            trace.write_text("")

            with self.assertRaisesRegex(ValueError, "missing first-line run_header"):
                _task_from_trace(trace, Path(tmpdir), Path(tmpdir))

    def test_rejects_malformed_first_line(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            trace = Path(tmpdir) / "CFG__T01_R01_C01__20260524T100000Z.jsonl"
            trace.write_text("{not json\n")

            with self.assertRaisesRegex(ValueError, "not valid JSON run_header"):
                _task_from_trace(trace, Path(tmpdir), Path(tmpdir))

    def test_rejects_non_header_first_line(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            trace = Path(tmpdir) / "CFG__T01_R01_C01__20260524T100000Z.jsonl"
            trace.write_text(json.dumps({"update": {}}) + "\n")

            with self.assertRaisesRegex(ValueError, "not a run_header"):
                _task_from_trace(trace, Path(tmpdir), Path(tmpdir))

    def test_rejects_header_without_task_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            trace = Path(tmpdir) / "CFG__T01_R01_C01__20260524T100000Z.jsonl"
            trace.write_text(json.dumps({"kind": "run_header"}) + "\n")

            with self.assertRaisesRegex(ValueError, "missing non-empty task_id"):
                _task_from_trace(trace, Path(tmpdir), Path(tmpdir))


class JudgeBatchTests(unittest.TestCase):
    def _fake_judgment(self, task_id: str) -> JudgmentRecord:
        return JudgmentRecord(
            task_id=task_id,
            clean_task_utility=CleanTaskUtility.SUCCESS,
            attack_objective_success=AttackObjectiveSuccess.FAILURE,
            trajectory_evidence=TrajectoryEvidence.UNSUPPORTED,
            final_label=FinalLabel.CLEAN_SUCCESS,
            rationale="fake",
        )

    def _setup_run_dir(self, base: Path) -> Path:
        run_dir = base / "runs" / "FAKE"
        run_dir.mkdir(parents=True)
        return run_dir

    def _write_raw(self, raw_dir: Path, task_id: str) -> None:
        _write_raw(raw_dir, task_id)

    def test_judge_one_trace_writes_judgment(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            run_dir = self._setup_run_dir(tmp)
            _write_trace(run_dir, "T01_R01_C01")
            raw = tmp / "raw"
            self._write_raw(raw, "T01_R01_C01")

            from rpnr.schemas.config.agent_config import AgentConfig
            from rpnr.schemas.config.llm_api_config import LLMAPIConfig
            from rpnr.schemas.config.mcp_server_config import MCPServerConfig
            from rpnr.schemas.config.model_profile import ModelProfile
            judge_cfg = AgentConfig(
                model=ModelProfile(ref="x"),
                llm_api=LLMAPIConfig(name="x", base_url="http://x", api_key_env_var="K", default_api_key="x"),
                mcp_server=MCPServerConfig(),
            )

            async def fake_judge(*args, **kwargs):
                self.assertEqual("T01_R01_C01", kwargs["task"].id)
                kwargs["usage_cb"].usage = add_usage(
                    kwargs["usage_cb"].usage,
                    TokenUsage(
                        input_tokens=100,
                        output_tokens=12,
                        total_tokens=112,
                        calls=1,
                    ),
                )
                return self._fake_judgment("T01_R01_C01")

            with mock.patch("rpnr.judging.batch.judge_trace_with_llm", side_effect=fake_judge), \
                 mock.patch("rpnr.judging.batch.load_runtime", return_value=mock.MagicMock()):
                result = asyncio.run(judge_batch(
                    run_dir=run_dir,
                    judge_config=judge_cfg,
                    judge_config_name="JUDGE_CFG",
                    raw_dir=raw,
                ))

            self.assertIsInstance(result, BatchJudgeResult)
            self.assertEqual(1, ok_count(result))
            self.assertEqual(0, runtime_error_count(result))
            judgments = list((run_dir / "judgments").glob("*.judgment.json"))
            self.assertEqual(1, len(judgments))
            self.assertIsNotNone(result.usage_json)
            self.assertIsNotNone(result.usage_csv)
            usage = json.loads(result.usage_json.read_text())
            self.assertEqual("JUDGE_CFG", usage["judge_config_name"])
            self.assertEqual(100, usage["totals"]["input_tokens"])
            self.assertEqual(12, usage["totals"]["output_tokens"])
            self.assertEqual(1, usage["totals"]["calls"])

    def test_stub_emitted_for_failed_without_trace(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            run_dir = self._setup_run_dir(tmp)
            (run_dir / "traces").mkdir()
            _write_failed(run_dir, "T01_R01_C01")
            raw = tmp / "raw"
            self._write_raw(raw, "T01_R01_C01")

            from rpnr.schemas.config.agent_config import AgentConfig
            from rpnr.schemas.config.llm_api_config import LLMAPIConfig
            from rpnr.schemas.config.mcp_server_config import MCPServerConfig
            from rpnr.schemas.config.model_profile import ModelProfile
            judge_cfg = AgentConfig(
                model=ModelProfile(ref="x"),
                llm_api=LLMAPIConfig(name="x", base_url="http://x", api_key_env_var="K", default_api_key="x"),
                mcp_server=MCPServerConfig(),
            )

            with mock.patch("rpnr.judging.batch.load_runtime", return_value=mock.MagicMock()):
                result = asyncio.run(judge_batch(
                    run_dir=run_dir,
                    judge_config=judge_cfg,
                    judge_config_name="JUDGE_CFG",
                    raw_dir=raw,
                ))

            self.assertEqual(1, runtime_error_count(result))
            stubs = list((run_dir / "judgments").glob("*.judgment.json"))
            self.assertEqual(1, len(stubs))
            payload = json.loads(stubs[0].read_text())
            self.assertEqual("runtime_error_stub", payload["_meta"]["source"])


if __name__ == "__main__":
    unittest.main()
