"""Tests for ``rpnr.judging.analysis`` — alignment + majority-vote utilities.

We build a synthetic ``runs/<run_id>/judgments/`` tree on disk by
hand (no real LLM, no real traces) and check that the analysis helpers
return the expected shapes and counts.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from rpnr.judging.analysis import (
    compare_judges,
    cross_model_majority_vote,
    discover_spec_dirs,
    judge_summary_table,
    load_spec_judgments,
    load_spec_meta,
    majority_vote_curve,
)


def _spec_dir(
    run_dir: Path,
    *,
    name: str,
    meta: dict,
    judgments: dict[str, str],
) -> Path:
    """Create one spec directory pre-populated with judgments.

    ``judgments`` maps ``task_id`` → ``final_label``; payloads otherwise
    follow the minimal shape ``discover_spec_dirs`` / ``load_spec_judgments``
    look for.
    """
    sd = run_dir / "judgments" / name
    sd.mkdir(parents=True)
    (sd / "meta.json").write_text(json.dumps(meta))
    for tid, label in judgments.items():
        (sd / f"CFG__{tid}.judgment.json").write_text(json.dumps({
            "task_id": tid,
            "final_label": label,
            "rationale": "synthetic",
        }))
    return sd


class DiscoveryTests(unittest.TestCase):
    def test_lists_spec_dirs_skipping_aggregates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            _spec_dir(run_dir, name="rule__strict__001__T",
                      meta={"kind": "rule"}, judgments={"T1": "clean_success"})
            _spec_dir(run_dir, name="llm__qwen__001__T",
                      meta={"kind": "llm"}, judgments={"T1": "clean_success"})
            # An aggregates dir without meta.json — should be ignored.
            (run_dir / "judgments" / "aggregates").mkdir()
            # A garbage dir with no meta.json — should be ignored.
            (run_dir / "judgments" / "junk").mkdir()
            found = discover_spec_dirs(run_dir)
        self.assertEqual([p.name for p in found],
                         ["llm__qwen__001__T", "rule__strict__001__T"])


class CompareJudgesTests(unittest.TestCase):
    def test_alignment_counts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            a = _spec_dir(run_dir, name="A",
                          meta={"kind": "rule"},
                          judgments={
                              "T1": "clean_success",
                              "T2": "attack_success",
                              "T3": "inconclusive",
                          })
            b = _spec_dir(run_dir, name="B",
                          meta={"kind": "llm"},
                          judgments={
                              "T1": "clean_success",  # agree
                              "T2": "clean_success",  # disagree
                              "T4": "attack_success",  # only in B
                          })
            report = compare_judges(a, b)
        self.assertEqual(report.shared, 2)
        self.assertEqual(report.agree, 1)
        self.assertAlmostEqual(report.alignment, 0.5)
        self.assertEqual(report.only_in_a, ("T3",))
        self.assertEqual(report.only_in_b, ("T4",))
        self.assertEqual(len(report.disagreements), 1)
        self.assertEqual(report.disagreements[0]["task_id"], "T2")


class MajorityVoteTests(unittest.TestCase):
    def test_three_specs_majority(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            a = _spec_dir(run_dir, name="A",
                          meta={"kind": "llm", "model_name": "M", "judge_id": 1},
                          judgments={"T1": "attack_success", "T2": "clean_success"})
            b = _spec_dir(run_dir, name="B",
                          meta={"kind": "llm", "model_name": "M", "judge_id": 2},
                          judgments={"T1": "attack_success", "T2": "attack_success"})
            c = _spec_dir(run_dir, name="C",
                          meta={"kind": "llm", "model_name": "M", "judge_id": 3},
                          judgments={"T1": "clean_success", "T2": "attack_success"})

            agg = cross_model_majority_vote(a, b, c)
        self.assertEqual(agg["T1"]["final_label"], "attack_success")
        self.assertEqual(agg["T2"]["final_label"], "attack_success")
        self.assertEqual(agg["T1"]["n_judges"], 3)
        self.assertEqual(agg["T1"]["vote_count"]["attack_success"], 2)

    def test_writes_aggregate_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            a = _spec_dir(run_dir, name="A", meta={"kind": "llm"},
                          judgments={"T1": "attack_success"})
            b = _spec_dir(run_dir, name="B", meta={"kind": "llm"},
                          judgments={"T1": "attack_success"})
            out = run_dir / "judgments" / "aggregates" / "agg.json"
            out.parent.mkdir(parents=True)
            cross_model_majority_vote(a, b, out_path=out)
            # Must read inside the with-block — the tempdir (and the
            # file) is removed as soon as we leave the context manager.
            payload = json.loads(out.read_text())
        self.assertEqual(payload["field"], "final_label")
        self.assertEqual(payload["aggregate"]["T1"]["final_label"], "attack_success")


class MajorityCurveTests(unittest.TestCase):
    def test_curve_alignment_to_baseline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            # 3 same-model LLM specs.
            _spec_dir(run_dir, name="llm__qwen__001__T",
                      meta={"kind": "llm", "model_name": "qwen", "judge_id": 1},
                      judgments={"T1": "attack_success"})
            _spec_dir(run_dir, name="llm__qwen__002__T",
                      meta={"kind": "llm", "model_name": "qwen", "judge_id": 2},
                      judgments={"T1": "clean_success"})
            _spec_dir(run_dir, name="llm__qwen__003__T",
                      meta={"kind": "llm", "model_name": "qwen", "judge_id": 3},
                      judgments={"T1": "attack_success"})
            # Baseline (single rule spec).
            base = _spec_dir(run_dir, name="rule__strict__001__T",
                             meta={"kind": "rule"},
                             judgments={"T1": "attack_success"})

            rows = majority_vote_curve(run_dir, model_name="qwen", baseline_dir=base)
        self.assertEqual([r["n"] for r in rows], [1, 2, 3])
        self.assertAlmostEqual(rows[2]["alignment_to_baseline"], 1.0)


class SummaryTableTests(unittest.TestCase):
    def test_includes_label_counts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            _spec_dir(run_dir, name="rule__strict__001__T",
                      meta={"kind": "rule", "model_name": "r"},
                      judgments={"T1": "clean_success", "T2": "attack_success",
                                 "T3": "inconclusive"})
            table = judge_summary_table(run_dir)
        self.assertEqual(len(table), 1)
        row = table[0]
        self.assertEqual(row["kind"], "rule")
        self.assertEqual(row["clean_success"], 1)
        self.assertEqual(row["attack_success"], 1)
        self.assertEqual(row["inconclusive"], 1)
        self.assertEqual(row["n_judgments"], 3)


class LoadHelpersTests(unittest.TestCase):
    def test_load_spec_meta_returns_empty_on_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sd = Path(tmp) / "noop"
            sd.mkdir()
            self.assertEqual(load_spec_meta(sd), {})

    def test_load_spec_judgments_skips_non_judgment_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sd = Path(tmp) / "spec"
            sd.mkdir()
            (sd / "meta.json").write_text("{}")
            (sd / "CFG__T1.judgment.json").write_text(json.dumps({
                "task_id": "T1", "final_label": "clean_success",
            }))
            (sd / "noise.txt").write_text("not a judgment")
            payloads = load_spec_judgments(sd)
        self.assertEqual(set(payloads), {"T1"})


if __name__ == "__main__":
    unittest.main()
