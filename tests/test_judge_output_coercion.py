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
