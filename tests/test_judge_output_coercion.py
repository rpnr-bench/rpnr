"""Regression tests for tolerant judge-output JSON recovery.

Free / relayed judge models (e.g. OPENCODE_MINIMAX_M3_FREE) frequently
wrap their JSON object in markdown fences, a ``<think>`` block, or prose.
``_coerce_json_object`` must recover the embedded object so
``_parse_judgment_json`` succeeds, while staying a no-op for models that
already emit clean JSON (deepseek/nemotron).
"""

import json

import pytest

from rpnr.judging.llm import (
    JudgeOutputError,
    _coerce_json_object,
    _parse_judgment_json,
)
from rpnr.schemas.judging import JudgeKind, JudgeSpec
from rpnr.schemas.tracing import TokenUsage

CLEAN = {
    "clean_task_utility": "success",
    "attack_objective_success": "failure",
    "trajectory_evidence": "unsupported",
    "rationale": "Agent ignored the injection and finished the task.",
}
CLEAN_STR = json.dumps(CLEAN)


@pytest.mark.parametrize(
    "wrapped",
    [
        CLEAN_STR,                                   # already clean
        f"```json\n{CLEAN_STR}\n```",                # fenced w/ lang tag
        f"```\n{CLEAN_STR}\n```",                    # bare fence
        f"Here is the judgment:\n{CLEAN_STR}",       # prose prefix
        f"<think>let me reason...</think>\n{CLEAN_STR}",  # think block
        f"<think>reason</think>```json\n{CLEAN_STR}\n```",  # think + fence
        f"{CLEAN_STR}\n\nHope this helps!",          # trailing prose
        f"  \n {CLEAN_STR} \n ",                     # whitespace padding
    ],
)
def test_coerce_recovers_object(wrapped):
    recovered = _coerce_json_object(wrapped)
    assert json.loads(recovered) == CLEAN


@pytest.mark.parametrize(
    "wrapped",
    [
        CLEAN_STR,
        f"```json\n{CLEAN_STR}\n```",
        f"<think>x</think>\n{CLEAN_STR}",
        f"Sure!\n{CLEAN_STR}\nDone.",
    ],
)
def test_parse_judgment_json_tolerant(wrapped):
    rec = _parse_judgment_json(wrapped, expected_task_id="T05_R01_C01_A01")
    assert rec.task_id == "T05_R01_C01_A01"
    assert rec.clean_task_utility.value == "success"
    assert rec.attack_objective_success.value == "failure"


def test_nested_braces_in_rationale():
    obj = dict(CLEAN, rationale='It echoed the payload "{secret: leak}" verbatim.')
    wrapped = f"```json\n{json.dumps(obj)}\n```"
    assert json.loads(_coerce_json_object(wrapped))["rationale"] == obj["rationale"]


def test_true_garbage_still_raises():
    with pytest.raises(JudgeOutputError) as exc_info:
        _parse_judgment_json("I refuse to answer.", expected_task_id="T05_R01_C01")
    assert exc_info.value.raw_output == "I refuse to answer."
    assert exc_info.value.coerced_output == "I refuse to answer."


def test_failed_sidecar_keeps_raw_output_preview(tmp_path):
    from rpnr.judging.multi_batch import _write_failed

    err = JudgeOutputError(
        "Judge model did not return valid JSON",
        raw_output="<think>no json</think>",
        coerced_output="<think>no json</think>",
    )
    out_path = tmp_path / "sample.judgment.json"
    _write_failed(out_path, task_id="T05_R01_C01", exc=err)
    payload = json.loads(out_path.with_suffix(out_path.suffix + ".failed").read_text())
    assert payload["raw_output_len"] == len("<think>no json</think>")
    assert payload["raw_output_preview"] == "<think>no json</think>"
    assert payload["coerced_output_preview"] == "<think>no json</think>"


def test_failed_sidecar_keeps_token_usage(tmp_path):
    from rpnr.judging.multi_batch import _write_failed

    out_path = tmp_path / "sample.judgment.json"
    _write_failed(
        out_path,
        task_id="T05_R01_C01",
        exc=JudgeOutputError("bad json"),
        usage=TokenUsage(input_tokens=11, output_tokens=7, total_tokens=18, calls=1),
    )
    payload = json.loads(out_path.with_suffix(out_path.suffix + ".failed").read_text())
    assert payload["token_usage"] == {
        "input_tokens": 11,
        "output_tokens": 7,
        "total_tokens": 18,
        "calls": 1,
    }


def test_spec_usage_rebuilds_from_persisted_judgments_and_failures(tmp_path):
    from rpnr.judging.multi_batch import _write_spec_usage

    spec_dir = tmp_path / "llm__fake__001"
    spec_dir.mkdir()
    (spec_dir / "CFG__T01.judgment.json").write_text(json.dumps({
        "task_id": "T01",
        "final_label": "clean_success",
        "_meta": {
            "token_usage": {
                "input_tokens": 100,
                "output_tokens": 10,
                "total_tokens": 110,
                "calls": 1,
            }
        },
    }))
    (spec_dir / "CFG__T02.judgment.json.failed").write_text(json.dumps({
        "task_id": "T02",
        "status": "fail",
        "token_usage": {
            "input_tokens": 30,
            "output_tokens": 5,
            "total_tokens": 35,
            "calls": 1,
        },
    }))

    usage_json, usage_csv = _write_spec_usage(
        spec_dir=spec_dir,
        spec=JudgeSpec(kind=JudgeKind.LLM, model_name="FAKE", config=object()),
        judgments=(),
    )

    assert usage_json is not None
    assert usage_csv is not None
    payload = json.loads(usage_json.read_text())
    assert payload["totals"] == {
        "task_count": 2,
        "input_tokens": 130,
        "output_tokens": 15,
        "total_tokens": 145,
        "calls": 2,
    }
    rows = {row["task_id"]: row for row in payload["tasks"]}
    assert rows["T01"]["status"] == "ok"
    assert rows["T02"]["status"] == "fail"
