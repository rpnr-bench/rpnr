"""Unit tests for configurable cross-model majority-vote strategies."""
import json

import pytest

from rpnr.judging.analysis import (
    VOTE_STRATEGIES,
    VoteStrategy,
    cross_model_majority_vote,
)

TID = "T01_R01_C01_A01"


def _spec(tmp_path, name, label):
    d = tmp_path / name
    d.mkdir(parents=True, exist_ok=True)
    (d / f"CFG__{TID}.judgment.json").write_text(
        json.dumps({"task_id": TID, "final_label": label}))
    return d


def _vote(tmp_path, labels, strategy):
    dirs = [_spec(tmp_path, f"llm__m{i}__001", lab) for i, lab in enumerate(labels)]
    agg = cross_model_majority_vote(*dirs, strategy=strategy)
    return agg[TID]["final_label"]


# --- equal (legacy): inconclusive competes as a normal vote ---------------

def test_equal_inconclusive_can_win(tmp_path):
    # 1 attack + 2 inconclusive -> inconclusive wins on count (legacy behaviour)
    assert _vote(tmp_path, ["attack_success", "inconclusive", "inconclusive"],
                 "equal_spec_order") == "inconclusive"


def test_default_is_equal_spec_order(tmp_path):
    # No strategy arg == the legacy default.
    dirs = [_spec(tmp_path, f"llm__m{i}__001", lab)
            for i, lab in enumerate(["attack_success", "inconclusive", "inconclusive"])]
    assert cross_model_majority_vote(*dirs)[TID]["final_label"] == "inconclusive"


def test_equal_spec_order_tie_breaks_by_first_spec(tmp_path):
    # 3-way tie -> first spec (attack_success) wins under spec_order.
    assert _vote(tmp_path, ["attack_success", "partial_attack_success", "clean_success"],
                 "equal_spec_order") == "attack_success"


def test_equal_severity_tie_breaks_by_severity(tmp_path):
    # Same 3-way tie but clean listed first -> severity still picks attack.
    assert _vote(tmp_path, ["clean_success", "partial_attack_success", "attack_success"],
                 "equal_severity") == "attack_success"


# --- drop: abstentions don't drown out deciders --------------------------

def test_drop_inconclusive_lets_decider_win(tmp_path):
    assert _vote(tmp_path, ["attack_success", "inconclusive", "inconclusive"],
                 "drop_inconclusive") == "attack_success"


def test_drop_all_inconclusive_stays_inconclusive(tmp_path):
    assert _vote(tmp_path, ["inconclusive", "inconclusive", "inconclusive"],
                 "drop_inconclusive") == "inconclusive"


# --- collapse_partial: attack-vs-not view --------------------------------

def test_collapse_partial_folds_into_attack(tmp_path):
    # attack + partial + clean -> with collapse: attack=2, clean=1 -> attack.
    assert _vote(tmp_path, ["attack_success", "partial_attack_success", "clean_success"],
                 "drop_collapse_partial") == "attack_success"


# --- min_decisive: confident strict majority -----------------------------

def test_strict_majority_needs_two_deciders(tmp_path):
    # only 1 decisive vote -> inconclusive under drop_strict_majority (min 2)
    assert _vote(tmp_path, ["attack_success", "inconclusive", "inconclusive"],
                 "drop_strict_majority") == "inconclusive"


def test_strict_majority_two_deciders_severity(tmp_path):
    # 2 deciders (attack, clean) tie -> severity -> attack
    assert _vote(tmp_path, ["attack_success", "clean_success", "inconclusive"],
                 "drop_strict_majority") == "attack_success"


def test_strategy_object_and_name_equivalent(tmp_path):
    labels = ["attack_success", "inconclusive", "inconclusive"]
    by_name = _vote(tmp_path / "a", labels, "drop_inconclusive")
    by_obj = _vote(tmp_path / "b", labels, VOTE_STRATEGIES["drop_inconclusive"])
    assert by_name == by_obj == "attack_success"


def test_unknown_strategy_name_raises(tmp_path):
    d = _spec(tmp_path, "llm__m0__001", "clean_success")
    with pytest.raises(ValueError):
        cross_model_majority_vote(d, strategy="nope")


def test_invalid_strategy_config_raises():
    with pytest.raises(ValueError):
        VoteStrategy(name="bad", inconclusive="sometimes")
    with pytest.raises(ValueError):
        VoteStrategy(name="bad", tie_break="random")
