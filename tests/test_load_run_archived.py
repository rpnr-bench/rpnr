"""Regression: `load_run` must read archived result dirs with no run.json.

`runs/results/<CONFIG>/` ships only `traces/` (+ `judgments/`) and no
`run.json`. The loader used to raise `FileNotFoundError`; it now
synthesises provenance, recovering `config_name` from the trace
filenames so re-judge output paths still line up.
"""

from __future__ import annotations

import json
from pathlib import Path

from rpnr.tracing.load import load_run


def _write_trace(traces_dir: Path, name: str) -> None:
    traces_dir.mkdir(parents=True, exist_ok=True)
    (traces_dir / name).write_text(
        json.dumps({"kind": "run_header", "task_id": "T01_R01_C01"}) + "\n"
    )


def test_load_run_without_run_json(tmp_path: Path) -> None:
    run_dir = tmp_path / "results" / "MIMO_V2_5_PRO"
    _write_trace(run_dir / "traces", "MIMO_V2_5_PRO__T01_R01_C01.jsonl")
    _write_trace(run_dir / "traces", "MIMO_V2_5_PRO__T01_R01_C01_A01.jsonl")

    result = load_run(run_dir)

    assert result.run_json_path is None
    assert result.config_name == "MIMO_V2_5_PRO"
    assert {r.task_id for r in result.results} == {
        "T01_R01_C01",
        "T01_R01_C01_A01",
    }
    assert all(r.status == "ok" for r in result.results)


def test_load_run_with_run_json_still_uses_it(tmp_path: Path) -> None:
    run_dir = tmp_path / "RUN_X"
    _write_trace(run_dir / "traces", "CFG__T01_R01_C01__20260101T000000Z.jsonl")
    (run_dir / "run.json").write_text(
        json.dumps(
            {
                "config_name": "EXPLICIT_CFG",
                "started_at": "2026-01-01T00:00:00",
                "finished_at": "2026-01-01T01:00:00",
                "artefact_warnings": ["w1"],
            }
        )
    )

    result = load_run(run_dir)

    assert result.run_json_path == run_dir / "run.json"
    assert result.config_name == "EXPLICIT_CFG"
    assert result.artefact_warnings == ("w1",)
