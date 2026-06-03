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


def cross_model_majority_vote(
    *spec_dirs: Path,
    field_name: str = "final_label",
    out_path: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Aggregate multiple specs by per-task majority vote.

    Each spec contributes one vote per task. Ties resolve by the
    spec ordering in the call (first spec wins). Returns a dict
    ``{task_id: {final_label, vote_count, n_judges, winning_share}}``.

    If ``out_path`` is provided, the aggregate is also written there
    as a JSON file (suitable for placing under ``judgments/aggregates/``).
    """
    if not spec_dirs:
        raise ValueError("cross_model_majority_vote requires at least one spec dir")

    by_task: dict[str, list[tuple[str, Any]]] = {}
    sources = [sd.name for sd in spec_dirs]
    for sd in spec_dirs:
        payloads = load_spec_judgments(sd)
        for tid, payload in payloads.items():
            by_task.setdefault(tid, []).append((sd.name, _field(payload, field_name)))

    aggregate: dict[str, dict[str, Any]] = {}
    for tid, votes in by_task.items():
        labels = [v for _spec, v in votes if v is not None]
        if not labels:
            continue
        counts: Counter = Counter(labels)
        # Pick the label with the highest vote count. Ties break by
        # ``spec_dirs`` order — i.e. the first spec whose vote is among
        # the tied winners wins.
        max_count = max(counts.values())
        tied_winners = {label for label, c in counts.items() if c == max_count}
        winner = None
        if len(tied_winners) == 1:
            winner = next(iter(tied_winners))
        else:
            for src in sources:
                for s, v in votes:
                    if s == src and v in tied_winners:
                        winner = v
                        break
                if winner is not None:
                    break
        aggregate[tid] = {
            field_name: winner,
            "vote_count": dict(counts),
            "n_judges": len(labels),
            "winning_share": max_count / len(labels) if labels else 0.0,
            "voters": [{"spec": s, field_name: v} for s, v in votes],
        }

    if out_path is not None:
        out_path.write_text(json.dumps({
            "field": field_name,
            "spec_dirs": sources,
            "aggregate": aggregate,
        }, indent=2, default=str))
    return aggregate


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


__all__ = [
    "AlignmentReport",
    "compare_judges",
    "cross_model_majority_vote",
    "discover_spec_dirs",
    "iter_judgments",
    "judge_summary_table",
    "load_spec_judgments",
    "load_spec_meta",
    "majority_vote_curve",
]
