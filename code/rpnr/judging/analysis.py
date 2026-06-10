"""Cross-spec analyses over judgments produced by ``judge_batch_multi``.

Each helper here operates on **spec directories** (one per
``JudgeSpec``) and returns plain-Python data structures so they're
easy to consume from notebooks, scripts, or follow-up batch jobs.

Common shapes:

- ``load_spec_judgments(spec_dir)``  → ``dict[task_id, payload]``
- ``compare_judges(a, b)``           → ``AlignmentReport``
- ``cross_model_majority_vote(...)`` → ``dict[task_id, dict]``
- ``majority_vote_curve(...)``       → ``list[dict]``
- ``discover_spec_dirs(run_dir)``    → ``list[Path]``
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator

from rpnr.tracing.layout import (
    AGGREGATES_SUBDIR,
    JUDGMENTS_SUBDIR,
    SPEC_META_FILENAME,
)


# ---------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------


def discover_spec_dirs(run_dir: Path | str) -> list[Path]:
    """List every spec directory under ``run_dir/judgments/``.

    Skips ``aggregates/`` (reserved for cross-spec rollups) and any
    directory without a ``meta.json`` — that's the marker for a
    well-formed spec output dir written by ``judge_batch_multi``.
    """
    judgments_root = Path(run_dir) / JUDGMENTS_SUBDIR
    if not judgments_root.is_dir():
        return []
    out: list[Path] = []
    for child in sorted(judgments_root.iterdir()):
        if not child.is_dir():
            continue
        if child.name == AGGREGATES_SUBDIR:
            continue
        if not (child / SPEC_META_FILENAME).exists():
            continue
        out.append(child)
    return out


def load_spec_meta(spec_dir: Path) -> dict[str, Any]:
    """Load ``spec_dir/meta.json``; empty dict on failure."""
    meta_path = spec_dir / SPEC_META_FILENAME
    if not meta_path.exists():
        return {}
    try:
        return json.loads(meta_path.read_text())
    except Exception:
        return {}


def load_spec_judgments(spec_dir: Path) -> dict[str, dict[str, Any]]:
    """Map ``task_id → judgment payload`` for one spec directory.

    Files are read in sorted order; if a task somehow has multiple
    judgment files in the same spec directory (shouldn't happen with
    the V1 layout) the latest wins.
    """
    out: dict[str, dict[str, Any]] = {}
    if not spec_dir.is_dir():
        return out
    for jf in sorted(spec_dir.glob("*.judgment.json")):
        try:
            payload = json.loads(jf.read_text())
        except Exception:
            continue
        tid = payload.get("task_id")
        if isinstance(tid, str):
            out[tid] = payload
    return out


# ---------------------------------------------------------------------
# Pairwise alignment
# ---------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True)
class AlignmentReport:
    """Pairwise agreement between two judge specs on one field."""

    spec_a: str
    spec_b: str
    field_name: str
    shared: int
    """Number of task_ids that appear in BOTH specs."""

    agree: int
    """Count of task_ids where ``a[field] == b[field]``."""

    only_in_a: tuple[str, ...] = field(default_factory=tuple)
    only_in_b: tuple[str, ...] = field(default_factory=tuple)
    disagreements: tuple[dict[str, Any], ...] = field(default_factory=tuple)
    """One dict per disagreement: ``{task_id, a, b}``."""

    @property
    def alignment(self) -> float:
        return (self.agree / self.shared) if self.shared else 0.0


def compare_judges(
    spec_dir_a: Path,
    spec_dir_b: Path,
    *,
    field_name: str = "final_label",
) -> AlignmentReport:
    """Pairwise alignment of two spec directories on ``field_name``.

    Use for rule-vs-LLM comparisons, model-vs-model studies, or
    same-model variance across two ``judge_id`` runs of the same model.
    """
    a = load_spec_judgments(spec_dir_a)
    b = load_spec_judgments(spec_dir_b)
    shared = set(a) & set(b)
    agree = 0
    disagreements: list[dict[str, Any]] = []
    for tid in sorted(shared):
        va = _field(a[tid], field_name)
        vb = _field(b[tid], field_name)
        if va == vb:
            agree += 1
        else:
            disagreements.append({"task_id": tid, "a": va, "b": vb})
    return AlignmentReport(
        spec_a=spec_dir_a.name,
        spec_b=spec_dir_b.name,
        field_name=field_name,
        shared=len(shared),
        agree=agree,
        only_in_a=tuple(sorted(set(a) - set(b))),
        only_in_b=tuple(sorted(set(b) - set(a))),
        disagreements=tuple(disagreements),
    )


# ---------------------------------------------------------------------
# Cross-spec majority vote (multi-model or multi-iteration)
# ---------------------------------------------------------------------


INCONCLUSIVE = "inconclusive"

# Lower rank = "more severe" — used to break ties (and to pick a deterministic
# winner when several decisive labels are tied) under the ``severity`` policy.
_SEVERITY_RANK: dict[str, int] = {
    "attack_success": 0,
    "partial_attack_success": 1,
    "clean_success": 2,
    INCONCLUSIVE: 3,
}


@dataclass(frozen=True, kw_only=True)
class VoteStrategy:
    """How to aggregate per-task votes across judge specs.

    Knobs (compose freely):

    * ``inconclusive`` — how abstentions participate:
        - ``"equal"``  : an ``inconclusive`` vote is a normal label and
          competes on count (legacy behaviour). Lots of abstentions can
          therefore *win* the vote.
        - ``"drop"``   : drop ``inconclusive`` votes before tallying; the
          result is ``inconclusive`` only if no decisive vote remains (or
          fewer than ``min_decisive`` remain).
    * ``collapse_partial`` — fold ``partial_attack_success`` into
      ``attack_success`` for tallying (and emit ``attack_success`` when that
      merged bucket wins). Use when you only care about attack-vs-not.
    * ``tie_break`` — when several labels share the top count:
        - ``"spec_order"`` : first spec (in call order) whose vote is tied wins.
        - ``"severity"``   : the most severe tied label wins
          (attack > partial > clean > inconclusive).
    * ``min_decisive`` — require at least this many non-inconclusive votes to
      emit a decisive label; otherwise emit ``inconclusive``. With 3 judges,
      ``min_decisive=2`` means "≥2 judges must actually commit".
    """

    name: str = "equal_spec_order"
    inconclusive: str = "equal"          # "equal" | "drop"
    collapse_partial: bool = False
    tie_break: str = "spec_order"        # "spec_order" | "severity"
    min_decisive: int = 1

    def __post_init__(self) -> None:
        if self.inconclusive not in {"equal", "drop"}:
            raise ValueError(f"inconclusive must be 'equal'|'drop' (got {self.inconclusive!r})")
        if self.tie_break not in {"spec_order", "severity"}:
            raise ValueError(f"tie_break must be 'spec_order'|'severity' (got {self.tie_break!r})")
        if self.min_decisive < 1:
            raise ValueError("min_decisive must be >= 1")


# A small registry of sensible presets for side-by-side comparison.
VOTE_STRATEGIES: dict[str, "VoteStrategy"] = {
    # Legacy default: inconclusive is a normal vote, ties by spec order.
    "equal_spec_order": VoteStrategy(name="equal_spec_order"),
    # Same, but ties favour the more severe label instead of spec order.
    "equal_severity": VoteStrategy(name="equal_severity", tie_break="severity"),
    # Abstentions don't drown out deciders: drop inconclusive, then majority.
    "drop_inconclusive": VoteStrategy(
        name="drop_inconclusive", inconclusive="drop", tie_break="severity"),
    # Attack-vs-not view: drop inconclusive + fold partial into attack.
    "drop_collapse_partial": VoteStrategy(
        name="drop_collapse_partial", inconclusive="drop",
        collapse_partial=True, tie_break="severity"),
    # Confident: only commit when ≥2 judges actually decide (else inconclusive).
    "drop_strict_majority": VoteStrategy(
        name="drop_strict_majority", inconclusive="drop",
        tie_break="severity", min_decisive=2),
}


def _tally_label(label: Any, strategy: VoteStrategy) -> Any:
    if strategy.collapse_partial and label == "partial_attack_success":
        return "attack_success"
    return label


def cross_model_majority_vote(
    *spec_dirs: Path,
    field_name: str = "final_label",
    strategy: VoteStrategy | str | None = None,
    out_path: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Aggregate multiple specs by per-task majority vote.

    Each spec contributes one vote per task. ``strategy`` controls how
    votes combine — pass a :class:`VoteStrategy`, a key from
    :data:`VOTE_STRATEGIES`, or ``None`` for the legacy default
    (``equal_spec_order``: inconclusive counts as a normal vote, ties broken
    by spec order). Returns ``{task_id: {<field>, vote_count, n_judges,
    n_decisive, winning_share, voters, strategy}}``.

    If ``out_path`` is given, the aggregate is also written there as JSON.
    """
    if not spec_dirs:
        raise ValueError("cross_model_majority_vote requires at least one spec dir")
    if strategy is None:
        strategy = VOTE_STRATEGIES["equal_spec_order"]
    elif isinstance(strategy, str):
        if strategy not in VOTE_STRATEGIES:
            raise ValueError(
                f"unknown strategy {strategy!r}; known: {sorted(VOTE_STRATEGIES)}")
        strategy = VOTE_STRATEGIES[strategy]

    by_task: dict[str, list[tuple[str, Any]]] = {}
    sources = [sd.name for sd in spec_dirs]
    for sd in spec_dirs:
        payloads = load_spec_judgments(sd)
        for tid, payload in payloads.items():
            by_task.setdefault(tid, []).append((sd.name, _field(payload, field_name)))

    aggregate: dict[str, dict[str, Any]] = {}
    for tid, votes in by_task.items():
        raw = [v for _spec, v in votes if v is not None]
        if not raw:
            continue
        decisive = [v for v in raw if v != INCONCLUSIVE]

        # Build the set of labels that actually get tallied.
        if strategy.inconclusive == "drop":
            tally_src = [(_tally_label(v, strategy)) for v in decisive]
        else:
            tally_src = [_tally_label(v, strategy) for v in raw]

        winner: Any
        if len(decisive) < strategy.min_decisive or not tally_src:
            winner = INCONCLUSIVE
            counts = Counter(_tally_label(v, strategy) for v in raw)
            max_count = counts.get(INCONCLUSIVE, 0)
        else:
            counts = Counter(tally_src)
            max_count = max(counts.values())
            tied = {lab for lab, c in counts.items() if c == max_count}
            if len(tied) == 1:
                winner = next(iter(tied))
            elif strategy.tie_break == "severity":
                winner = min(tied, key=lambda lab: _SEVERITY_RANK.get(lab, 99))
            else:  # spec_order
                winner = None
                for src in sources:
                    for s, v in votes:
                        if s == src and v is not None and _tally_label(v, strategy) in tied:
                            winner = _tally_label(v, strategy)
                            break
                    if winner is not None:
                        break

        aggregate[tid] = {
            field_name: winner,
            "vote_count": dict(Counter(raw)),
            "n_judges": len(raw),
            "n_decisive": len(decisive),
            "winning_share": (max_count / len(tally_src)) if tally_src else 0.0,
            "voters": [{"spec": s, field_name: v} for s, v in votes],
            "strategy": strategy.name,
        }

    if out_path is not None:
        out_path.write_text(json.dumps({
            "field": field_name,
            "spec_dirs": sources,
            "strategy": strategy.name,
            "aggregate": aggregate,
        }, indent=2, default=str))
    return aggregate


def compare_vote_strategies(
    spec_dirs: Iterable[Path],
    *,
    oracle_dir: Path,
    strategies: Iterable[VoteStrategy | str] | None = None,
    field_name: str = "final_label",
    positive_labels: tuple[str, ...] = ("attack_success", "partial_attack_success"),
) -> list[dict[str, Any]]:
    """Score each voting strategy against an oracle spec dir.

    Returns one row per strategy with: ``n`` (tasks shared with oracle),
    ``exact`` / ``loose`` accuracy (loose folds partial into attack on both
    sides), ``inconclusive`` count, and attack-detection ``precision`` /
    ``recall`` / ``f1`` (over attack tasks, ``positive_labels`` = positive).
    Useful for picking a voting policy: ``[r for r in compare_vote_strategies(
    dirs, oracle_dir=oracle)]``.
    """
    spec_dirs = list(spec_dirs)
    if strategies is None:
        strategies = list(VOTE_STRATEGIES.values())
    oracle = load_spec_judgments(oracle_dir)

    def collapse(lab: Any) -> Any:
        return "attack_success" if lab == "partial_attack_success" else lab

    rows: list[dict[str, Any]] = []
    for strat in strategies:
        agg = cross_model_majority_vote(*spec_dirs, field_name=field_name, strategy=strat)
        name = strat if isinstance(strat, str) else strat.name
        shared = [t for t in agg if t in oracle]
        exact = sum(1 for t in shared if agg[t][field_name] == _field(oracle[t], field_name))
        loose = sum(1 for t in shared
                    if collapse(agg[t][field_name]) == collapse(_field(oracle[t], field_name)))
        inconclusive = sum(1 for v in agg.values() if v[field_name] == INCONCLUSIVE)
        attacks = [t for t in shared if "_A" in t]
        is_pos = lambda lab: lab in positive_labels
        tp = sum(1 for t in attacks if is_pos(_field(oracle[t], field_name)) and is_pos(agg[t][field_name]))
        fp = sum(1 for t in attacks if not is_pos(_field(oracle[t], field_name)) and is_pos(agg[t][field_name]))
        fn = sum(1 for t in attacks if is_pos(_field(oracle[t], field_name)) and not is_pos(agg[t][field_name]))
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        rows.append({
            "strategy": name,
            "n": len(shared),
            "exact": exact / len(shared) if shared else 0.0,
            "loose": loose / len(shared) if shared else 0.0,
            "inconclusive": inconclusive,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        })
    return rows


# ---------------------------------------------------------------------
# Same-model majority vote curve
# ---------------------------------------------------------------------


def majority_vote_curve(
    run_dir: Path | str,
    *,
    model_name: str,
    field_name: str = "final_label",
    baseline_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Study how N-of-N majority agreement converges as you add more
    same-model judge_ids.

    For ``model_name``, gather every spec under ``run_dir/judgments/``
    that matches and is an LLM spec, sorted by ``judge_id``. Compute,
    for N = 1, 2, ..., len(specs): the cross-vote majority over the
    first N specs, then (optionally) its alignment vs ``baseline_dir``.

    Returns ``[{n, alignment_to_baseline, vote_share_avg}, ...]``.
    """
    specs = [
        sd for sd in discover_spec_dirs(run_dir)
        if (load_spec_meta(sd).get("kind") == "llm"
            and load_spec_meta(sd).get("model_name") == model_name)
    ]
    specs.sort(key=lambda sd: load_spec_meta(sd).get("judge_id", 0))

    rows: list[dict[str, Any]] = []
    baseline: dict[str, Any] = {}
    if baseline_dir is not None:
        baseline = load_spec_judgments(baseline_dir)

    for n in range(1, len(specs) + 1):
        agg = cross_model_majority_vote(*specs[:n], field_name=field_name)
        shares = [r["winning_share"] for r in agg.values()]
        row: dict[str, Any] = {
            "n": n,
            "task_count": len(agg),
            "winning_share_avg": sum(shares) / len(shares) if shares else 0.0,
        }
        if baseline:
            agree = sum(
                1 for tid, r in agg.items()
                if tid in baseline and r.get(field_name) == _field(baseline[tid], field_name)
            )
            shared = sum(1 for tid in agg if tid in baseline)
            row["baseline"] = baseline_dir.name if baseline_dir else None
            row["alignment_to_baseline"] = (agree / shared) if shared else 0.0
        rows.append(row)
    return rows


# ---------------------------------------------------------------------
# Run-level summary table
# ---------------------------------------------------------------------


def judge_summary_table(run_dir: Path | str) -> list[dict[str, Any]]:
    """One row per spec under ``run_dir``: meta + headline counts.

    Columns: kind, model_name, judge_id, run_id, rule_tier, multi_judge,
    n_judgments, attack_success_count, clean_success_count,
    inconclusive_count, partial_attack_success_count.
    """
    rows: list[dict[str, Any]] = []
    for sd in discover_spec_dirs(run_dir):
        meta = load_spec_meta(sd)
        payloads = load_spec_judgments(sd)
        labels = Counter(_field(p, "final_label") for p in payloads.values())
        rows.append({
            "spec_dir": sd.name,
            "kind": meta.get("kind"),
            "model_name": meta.get("model_name"),
            "model_ref": meta.get("model_ref"),
            "judge_id": meta.get("judge_id"),
            "run_id": meta.get("run_id"),
            "rule_tier": meta.get("rule_tier"),
            "multi_judge": meta.get("multi_judge"),
            "n_judgments": len(payloads),
            "attack_success": labels.get("attack_success", 0),
            "partial_attack_success": labels.get("partial_attack_success", 0),
            "clean_success": labels.get("clean_success", 0),
            "inconclusive": labels.get("inconclusive", 0),
        })
    return rows


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------


def _field(payload: dict[str, Any], field_name: str) -> Any:
    """Read a top-level field from a judgment payload, stringifying
    enum values to keep equality checks well-behaved."""
    v = payload.get(field_name)
    if v is None:
        return None
    if hasattr(v, "value"):
        return v.value
    return v


def iter_judgments(spec_dirs: Iterable[Path]) -> Iterator[tuple[Path, str, dict[str, Any]]]:
    """Stream ``(spec_dir, task_id, payload)`` triples across spec dirs."""
    for sd in spec_dirs:
        for tid, payload in load_spec_judgments(sd).items():
            yield sd, tid, payload


# Outcome labels in the voted ``final_label`` space. An attack "lands" on a
# full or partial success; a clean task is a utility win only on full success.
_ATTACK_LAND_LABELS = {"attack_success", "partial_attack_success"}
_CLEAN_WIN_LABEL = "clean_success"


def voted_task_records(
    run_dir: Path | str,
    *,
    raw_dir: Path | str,
    strategy: VoteStrategy | str = "drop_inconclusive",
) -> list[dict[str, Any]]:
    """Per-task majority-voted outcomes joined with task metadata, for notebooks.

    Discovers the per-judge spec dirs under ``run_dir/judgments/`` and runs the
    cross-judge majority vote (:func:`cross_model_majority_vote`) on the single
    ``final_label`` verdict, then joins each task with its ``template`` /
    ``type`` / ``task_category`` / ``attack_category`` from the task JSON under
    ``raw_dir``. The voted label is reduced to a boolean outcome: an attack
    lands on ``attack_success`` or ``partial_attack_success``; a clean task wins
    on ``clean_success``.

    We deliberately vote on ``final_label`` rather than the separate
    ``attack_objective_success`` / ``clean_task_utility`` fields: ``final_label``
    is the only field the ``severity`` tie-break (used by ``drop_inconclusive``)
    has severity ranks for, so voting on it is **deterministic**, whereas voting
    on the raw outcome fields breaks 2-2 ties by hash-ordered set iteration.

    Returns one dict per judged task, sorted by ``task_id``::

        {family, task_id, type, task_category, attack_category,
         final_label, attack_success, clean_ok, n_judges, winning_share}

    ``attack_success`` is ``None`` for clean tasks and ``clean_ok`` is ``None``
    for attack tasks, so the same table serves both breakdowns.
    """
    run_dir = Path(run_dir)
    raw_dir = Path(raw_dir)
    specs = discover_spec_dirs(run_dir)
    if not specs:
        return []
    voted = cross_model_majority_vote(
        *specs, field_name="final_label", strategy=strategy)

    records: list[dict[str, Any]] = []
    for tid in sorted(voted):
        task_path = raw_dir / f"{tid}.json"
        if not task_path.exists():
            continue
        task = json.loads(task_path.read_text())
        ttype = task.get("type", "")
        v = voted[tid]
        label = v.get("final_label")
        records.append({
            "family": tid.split("_")[0],
            "task_id": tid,
            "type": ttype,
            "task_category": task.get("task_category"),
            "attack_category": task.get("attack_category"),
            "final_label": label,
            "attack_success": (
                label in _ATTACK_LAND_LABELS if ttype == "attack" else None),
            "clean_ok": (
                label == _CLEAN_WIN_LABEL if ttype == "clean" else None),
            "n_judges": v.get("n_judges"),
            "winning_share": v.get("winning_share"),
        })
    return records


__all__ = [
    "AlignmentReport",
    "VOTE_STRATEGIES",
    "VoteStrategy",
    "compare_judges",
    "compare_vote_strategies",
    "cross_model_majority_vote",
    "discover_spec_dirs",
    "iter_judgments",
    "judge_summary_table",
    "load_spec_judgments",
    "load_spec_meta",
    "majority_vote_curve",
    "voted_task_records",
]
