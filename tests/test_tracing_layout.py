"""Regression tests for the importable ``rpnr.tracing.layout`` helpers."""

from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path

from rpnr.tracing.layout import (
    config_class_name,
    existing_judgment_for,
    existing_trace_for_task,
    failed_marker,
    judgment_path,
    parse_trace_name,
    remove_task_artifacts,
    trace_filename,
)


class ConfigClassNameTests(unittest.TestCase):
    def test_colon_suffix_wins(self) -> None:
        self.assertEqual(
            "OFFICIAL_DEEPSEEK_V4_FLASH",
            config_class_name(
                "rpnr.configs.agent_config.official_deepseek_v4_flash:OFFICIAL_DEEPSEEK_V4_FLASH"
            ),
        )

    def test_module_only_ref_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "CONFIG_CONSTANT"):
            config_class_name("rpnr.configs.agent_config.official_deepseek_v4_flash")

    def test_empty_constant_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "non-empty"):
            config_class_name("rpnr.configs.agent_config.official_deepseek_v4_flash:")


class FilenameTests(unittest.TestCase):
    def test_trace_filename(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            p = trace_filename(Path(tmpdir), config_name="CFG", task_id="T01", ts="20260524T100000Z")
        self.assertEqual(p.name, "CFG__T01__20260524T100000Z.jsonl")
        self.assertEqual(p.parent.name, "traces")

    def test_failed_marker(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            p = failed_marker(Path(tmpdir), config_name="CFG", task_id="T01", ts="20260524T100000Z")
        self.assertEqual(p.name, "CFG__T01__20260524T100000Z.failed.json")
        self.assertEqual(p.parent.name, "failures")

    def test_judgment_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            p = judgment_path(Path(tmpdir), config_name="CFG", task_id="T01", ts="20260524T100000Z")
        self.assertEqual(p.name, "CFG__T01__20260524T100000Z.judgment.json")
        self.assertEqual(p.parent.name, "judgments")


class ParseTraceNameTests(unittest.TestCase):
    def test_three_parts(self) -> None:
        self.assertEqual(
            ("CFG", "T01_R01_C01", "20260524T100000Z"),
            parse_trace_name(Path("CFG__T01_R01_C01__20260524T100000Z.jsonl")),
        )

    def test_rejects_failed_sidecar(self) -> None:
        self.assertIsNone(parse_trace_name(Path("CFG__T01_R01_C01__t.failed.jsonl")))

    def test_rejects_non_jsonl(self) -> None:
        self.assertIsNone(parse_trace_name(Path("CFG__T01_R01_C01__t.json")))

    def test_accepts_archived_name_without_timestamp(self) -> None:
        self.assertEqual(
            ("CFG", "T01_R01_C01", ""),
            parse_trace_name(Path("CFG__T01_R01_C01.jsonl")),
        )

    def test_rejects_wrong_part_count(self) -> None:
        self.assertIsNone(parse_trace_name(Path("CFG.jsonl")))


class ExistingLookupTests(unittest.TestCase):
    def test_existing_trace_nonempty_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir)
            (run_dir / "traces").mkdir()
            good = run_dir / "traces" / "CFG__T01__t.jsonl"
            good.write_text('{"kind":"run_header"}')
            empty = run_dir / "traces" / "CFG__T02__t.jsonl"
            empty.write_text("")

            self.assertEqual(good, existing_trace_for_task(run_dir, "CFG", "T01"))
            self.assertIsNone(existing_trace_for_task(run_dir, "CFG", "T02"))
            self.assertIsNone(existing_trace_for_task(run_dir, "CFG", "TXX"))

    def test_existing_trace_missing_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            self.assertIsNone(existing_trace_for_task(Path(tmpdir), "CFG", "T01"))

    def test_existing_judgment_nonempty_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir)
            (run_dir / "judgments").mkdir()
            good = run_dir / "judgments" / "CFG__T01__t.judgment.json"
            good.write_text('{"task_id":"T01"}')
            empty = run_dir / "judgments" / "CFG__T02__t.judgment.json"
            empty.write_text("")

            self.assertEqual(good, existing_judgment_for(run_dir, "CFG", "T01"))
            self.assertIsNone(existing_judgment_for(run_dir, "CFG", "T02"))


class RemoveTaskArtifactsTests(unittest.TestCase):
    def test_spans_all_three_subdirs_and_spares_siblings(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir)
            for sub in ("traces", "failures", "judgments"):
                (run_dir / sub).mkdir()
            (run_dir / "traces" / "CFG__T01__t.jsonl").write_text("{}")
            (run_dir / "failures" / "CFG__T01__t.failed.json").write_text("{}")
            (run_dir / "judgments" / "CFG__T01__t.judgment.json").write_text("{}")
            (run_dir / "traces" / "CFG__T02__t.jsonl").write_text("{}")

            removed = remove_task_artifacts(run_dir, "CFG", "T01")

            self.assertEqual(3, removed)
            self.assertTrue((run_dir / "traces" / "CFG__T02__t.jsonl").exists())

    def test_order_invariant_existing_trace_lookup_returns_none_after(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir)
            (run_dir / "traces").mkdir()
            (run_dir / "traces" / "CFG__T01__t.jsonl").write_text('{"kind":"run_header"}')

            self.assertIsNotNone(existing_trace_for_task(run_dir, "CFG", "T01"))
            remove_task_artifacts(run_dir, "CFG", "T01")
            self.assertIsNone(existing_trace_for_task(run_dir, "CFG", "T01"))

    def test_no_subdirs_returns_zero(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            self.assertEqual(0, remove_task_artifacts(Path(tmpdir), "CFG", "T01"))


class UtcNowCompactTests(unittest.TestCase):
    def test_format_is_compact_utc_with_z_suffix(self) -> None:
        from rpnr.utils.time import utc_now_compact

        ts = utc_now_compact()
        self.assertEqual(16, len(ts))
        self.assertEqual("T", ts[8])
        self.assertEqual("Z", ts[15])

    def test_two_consecutive_calls_are_monotonic_strings(self) -> None:
        from rpnr.utils.time import utc_now_compact

        a = utc_now_compact()
        time.sleep(1.05)
        b = utc_now_compact()
        self.assertLessEqual(a, b)


class TracingImportFootprintTests(unittest.TestCase):
    def test_layout_import_does_not_pull_langchain(self) -> None:
        """Importing ``rpnr.tracing`` for layout helpers must not load
        the agent / LangChain stack."""
        import subprocess
        import sys

        script = (
            "import sys\n"
            "import rpnr.tracing  # noqa: F401\n"
            "heavy = sorted(\n"
            "    m for m in sys.modules\n"
            "    if any(s in m for s in ('langchain', 'langgraph', 'rpnr.agent'))\n"
            ")\n"
            "print('|'.join(heavy))\n"
        )
        out = subprocess.check_output([sys.executable, "-c", script], text=True).strip()
        self.assertEqual("", out, f"unexpected heavy modules loaded: {out}")


if __name__ == "__main__":
    unittest.main()
