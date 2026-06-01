"""Enforce schema layer invariants:

1. Every module under ``rpnr.schemas`` declares at most one class,
   and that class body contains only field declarations (no methods,
   properties, classmethods, etc.).
2. The accessor helpers in the service modules return what their
   callers expect.
"""

from __future__ import annotations

import ast
import unittest
from datetime import datetime, timezone
from pathlib import Path

from rpnr.configs.helpers import model_ref, vllm_serve_args
from rpnr.judging.summary import (
    by_status as judge_by_status,
    count_status as judge_count_status,
    fail_count as judge_fail_count,
    ok_count as judge_ok_count,
    runtime_error_count,
    timeout_count as judge_timeout_count,
)
from rpnr.schemas import (
    BatchJudgeResult,
    BatchProgress,
    BatchRunResult,
    RunHeader,
    TaskRunResult,
    TraceJudgment,
)
from rpnr.schemas.config.agent_config import AgentConfig
from rpnr.schemas.config.llm_api_config import LLMAPIConfig
from rpnr.schemas.config.mcp_server_config import MCPServerConfig
from rpnr.schemas.config.model_profile import ModelProfile
from rpnr.schemas.config.vllm_server_config import VLLMServerConfig
from rpnr.tracing.serialize import make_run_header, run_header_to_jsonable
from rpnr.tracing.summary import (
    by_status,
    count_status,
    fail_count,
    ok_count,
    progress_counts,
    skip_count,
    timeout_count,
)


SCHEMAS_ROOT = Path(__file__).resolve().parents[1] / "code" / "rpnr" / "schemas"


class SchemaPurityTests(unittest.TestCase):
    """Walk every ``rpnr.schemas`` module and assert no class body
    contains methods/properties/classmethods. Dataclass fields
    (``AnnAssign``) and docstrings are fine."""

    ALLOWED_NODE_TYPES = (
        ast.AnnAssign,   # field declarations
        ast.Assign,      # rare default-value assignments
        ast.Expr,        # docstrings
        ast.Pass,
    )

    def test_no_behaviour_in_any_schema_class(self) -> None:
        violations: list[str] = []
        for path in sorted(SCHEMAS_ROOT.rglob("*.py")):
            if path.name == "__init__.py":
                continue
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                if not isinstance(node, ast.ClassDef):
                    continue
                for body_item in node.body:
                    if isinstance(body_item, self.ALLOWED_NODE_TYPES):
                        continue
                    rel = path.relative_to(SCHEMAS_ROOT.parents[2])
                    violations.append(
                        f"{rel}::{node.name} has {type(body_item).__name__}: "
                        f"{ast.unparse(body_item).splitlines()[0][:80]}"
                    )
        self.assertEqual(
            [], violations,
            "schema classes must declare fields only:\n"
            + "\n".join(violations),
        )

    def test_one_dataclass_per_file(self) -> None:
        """Each schema module owns at most one dataclass-bearing class.
        Type-alias-only / enum-only files are fine."""
        violations: list[str] = []
        for path in sorted(SCHEMAS_ROOT.rglob("*.py")):
            if path.name == "__init__.py":
                continue
            tree = ast.parse(path.read_text())
            class_defs = [n for n in tree.body if isinstance(n, ast.ClassDef)]
            if len(class_defs) > 1:
                rel = path.relative_to(SCHEMAS_ROOT.parents[2])
                names = ", ".join(c.name for c in class_defs)
                violations.append(f"{rel}: {len(class_defs)} classes ({names})")
        self.assertEqual([], violations, "schema files must contain one class each")


class TracingSummaryTests(unittest.TestCase):
    def _result(self, *statuses: str) -> BatchRunResult:
        return BatchRunResult(
            run_dir=Path("/tmp"),
            run_id="X",
            config_name="CFG",
            started_at=datetime.now(timezone.utc),
            finished_at=datetime.now(timezone.utc),
            results=tuple(
                TaskRunResult(task_id=f"T{i:02d}", status=s)
                for i, s in enumerate(statuses)
            ),
        )

    def test_by_status_filters_correctly(self) -> None:
        result = self._result("ok", "ok", "fail", "skip", "timeout")
        self.assertEqual(2, len(by_status(result, "ok")))
        self.assertEqual(1, len(by_status(result, "fail")))
        self.assertEqual(0, len(by_status(result, "ok")) - count_status(result, "ok"))

    def test_count_helpers(self) -> None:
        result = self._result("ok", "ok", "fail", "skip", "timeout")
        self.assertEqual(2, ok_count(result))
        self.assertEqual(1, skip_count(result))
        self.assertEqual(1, fail_count(result))
        self.assertEqual(1, timeout_count(result))

    def test_progress_counts_dict_shape(self) -> None:
        snap = BatchProgress(
            run_id="X",
            run_dir=Path("/tmp/X"),
            updated_at=datetime.now(timezone.utc),
            total=5,
            pending=1,
            in_progress=("T01",),
            ok=("T02", "T03"),
            skip=("T04",),
            fail=("T05",),
            timeout=(),
        )
        self.assertEqual(
            {"ok": 2, "skip": 1, "fail": 1, "timeout": 0},
            progress_counts(snap),
        )


class JudgingSummaryTests(unittest.TestCase):
    def _result(self, *statuses: str) -> BatchJudgeResult:
        return BatchJudgeResult(
            run_dir=Path("/tmp"),
            index_csv=None,
            started_at=datetime.now(timezone.utc),
            finished_at=datetime.now(timezone.utc),
            judgments=tuple(
                TraceJudgment(task_id=f"T{i:02d}", status=s)
                for i, s in enumerate(statuses)
            ),
        )

    def test_count_helpers(self) -> None:
        result = self._result("ok", "ok", "fail", "timeout", "runtime_error_stub")
        self.assertEqual(2, judge_ok_count(result))
        self.assertEqual(1, judge_fail_count(result))
        self.assertEqual(1, judge_timeout_count(result))
        self.assertEqual(1, runtime_error_count(result))

    def test_by_and_count_consistent(self) -> None:
        result = self._result("ok", "ok", "fail")
        self.assertEqual(judge_count_status(result, "ok"), len(judge_by_status(result, "ok")))


class RunHeaderServiceTests(unittest.TestCase):
    def test_make_run_header_pins_kind_discriminator(self) -> None:
        ts = datetime(2026, 5, 24, 12, 0, 0, tzinfo=timezone.utc)
        header = make_run_header(
            ts=ts, run_id="RID", config_name="CFG", task_id="T01",
            task_type="clean", eval_repo_git_sha="abc", dataset_version="v1",
            repo_slug="rpnr-bench/T01",
        )
        self.assertIsInstance(header, RunHeader)
        self.assertEqual("run_header", header.kind)
        self.assertEqual("T01", header.task_id)

    def test_run_header_to_jsonable_is_round_trip_safe(self) -> None:
        ts = datetime(2026, 5, 24, 12, 0, 0, tzinfo=timezone.utc)
        header = make_run_header(
            ts=ts, run_id="RID", config_name="CFG", task_id="T01",
            task_type="clean", eval_repo_git_sha="abc", dataset_version="v1",
            repo_slug="rpnr-bench/T01",
        )
        payload = run_header_to_jsonable(header)
        self.assertEqual("run_header", payload["kind"])
        self.assertEqual("2026-05-24T12:00:00+00:00", payload["ts"])
        self.assertEqual("T01", payload["task_id"])


class ConfigsHelpersTests(unittest.TestCase):
    def _agent(self, **model_kwargs) -> AgentConfig:
        return AgentConfig(
            model=ModelProfile(ref="org/m", **model_kwargs),
            llm_api=LLMAPIConfig(name="x", base_url="http://x", api_key_env_var="K"),
            mcp_server=MCPServerConfig(),
        )

    def test_model_ref_shorthand(self) -> None:
        cfg = self._agent()
        self.assertEqual("org/m", model_ref(cfg))

    def test_vllm_serve_args_minimal(self) -> None:
        server = VLLMServerConfig(port=9001, gpu_memory_utilization=0.5)
        model = ModelProfile(ref="org/m", max_model_len=4096)
        args = vllm_serve_args(server, model)
        self.assertEqual(args[:3], ["vllm", "serve", "org/m"])
        self.assertIn("--port", args)
        self.assertIn("9001", args)
        self.assertNotIn("--enable-auto-tool-choice", args)
        self.assertNotIn("--tool-call-parser", args)

    def test_vllm_serve_args_includes_optional_flags(self) -> None:
        server = VLLMServerConfig()
        model = ModelProfile(
            ref="org/m",
            tool_call_parser="hermes",
            enable_auto_tool_choice=True,
        )
        args = vllm_serve_args(server, model)
        self.assertIn("--enable-auto-tool-choice", args)
        self.assertIn("--tool-call-parser", args)
        self.assertIn("hermes", args)


if __name__ == "__main__":
    unittest.main()
