"""Tests for the aggregate CLI's judge-token resolution."""
import importlib.util
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "aggregate.py"
_spec = importlib.util.spec_from_file_location("aggregate_cli", _SCRIPT)
agg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(agg)


@pytest.mark.parametrize("token,slug", [
    ("deepseek_v4_flash", "opencode_deepseek_v4_flash"),
    ("deepseekv4flash", "opencode_deepseek_v4_flash"),
    ("mimo2.5", "opencode_mimo_v2_5"),
    ("mimo", "opencode_mimo_v2_5"),
    ("minimax_m2.7", "opencode_minimax_m2_7"),
    ("minimax", "opencode_minimax_m2_7"),
    ("qwen", "opencode_qwen3_6_plus"),
    ("kimi", "opencode_kimi_k2_5"),
    ("opencode_deepseek_v4_flash", "opencode_deepseek_v4_flash"),
])
def test_canon_mapping(token, slug):
    assert agg._canon(token) == slug


def test_canon_unknown():
    assert agg._canon("not_a_model") is None


def _fake_run(tmp_path, *spec_names):
    j = tmp_path / "judgments"
    for n in spec_names:
        (j / n).mkdir(parents=True, exist_ok=True)
    return tmp_path


def test_default_judges_all_001(tmp_path):
    run = _fake_run(tmp_path,
                    "llm__opencode_deepseek_v4_flash__001",
                    "llm__opencode_mimo_v2_5__001",
                    "llm__opencode_minimax_m2_7__001")
    got = [(lbl, sd.name) for lbl, sd in agg.resolve_judges(run, None)]
    assert got == [
        ("deepseek_v4_flash#001", "llm__opencode_deepseek_v4_flash__001"),
        ("mimo_v2_5#001", "llm__opencode_mimo_v2_5__001"),
        ("minimax_m2_7#001", "llm__opencode_minimax_m2_7__001"),
    ]


def test_repeated_model_auto_increments_id(tmp_path):
    run = _fake_run(tmp_path,
                    "llm__opencode_mimo_v2_5__001",
                    "llm__opencode_mimo_v2_5__002",
                    "llm__opencode_mimo_v2_5__003")
    got = [sd.name for _, sd in agg.resolve_judges(run, ["mimo2.5", "mimo2.5", "mimo2.5"])]
    assert got == [
        "llm__opencode_mimo_v2_5__001",
        "llm__opencode_mimo_v2_5__002",
        "llm__opencode_mimo_v2_5__003",
    ]


@pytest.mark.parametrize("tok", ["mimo2.5_003", "mimo2.5@3", "mimo2.5:3", "mimo2.5#3"])
def test_explicit_id_pin(tmp_path, tok):
    run = _fake_run(tmp_path, "llm__opencode_mimo_v2_5__003")
    got = [sd.name for _, sd in agg.resolve_judges(run, [tok])]
    assert got == ["llm__opencode_mimo_v2_5__003"]


def test_unknown_model_token_errors(tmp_path):
    run = _fake_run(tmp_path, "llm__opencode_mimo_v2_5__001")
    with pytest.raises(SystemExit):
        agg.resolve_judges(run, ["frobnicator"])


def test_missing_spec_dir_errors(tmp_path):
    run = _fake_run(tmp_path, "llm__opencode_mimo_v2_5__001")
    with pytest.raises(SystemExit):
        agg.resolve_judges(run, ["mimo2.5_009"])


@pytest.mark.parametrize("token", [
    "mimo_v2_5_pro", "mimo2.5pro", "mimopro", "mimo25pro", "official_mimo_v2_5_pro",
])
def test_mimo_pro_maps_to_official_slug(token):
    assert agg._canon(token) == "official_mimo_v2_5_pro"


def test_mimo_pro_distinct_from_plain_mimo():
    assert agg._canon("mimo2.5") == "opencode_mimo_v2_5"
    assert agg._canon("mimo2.5_pro") == "official_mimo_v2_5_pro"


def test_literal_slug_fallback(tmp_path):
    # a judge dir whose slug is NOT in SIMPLE_MODEL_MAP is still referenceable
    # by its exact slug (with optional llm__ prefix), via the dir-existence fallback.
    run = _fake_run(tmp_path, "llm__official_mimo_v2_5_pro__001",
                    "llm__some_custom_judge__002")
    got = [sd.name for _, sd in agg.resolve_judges(
        run, ["official_mimo_v2_5_pro", "some_custom_judge_002"])]
    assert got == ["llm__official_mimo_v2_5_pro__001", "llm__some_custom_judge__002"]
