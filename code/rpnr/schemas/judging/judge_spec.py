"""Specification for one judge applied to a batch of traces.

A ``JudgeSpec`` describes exactly one (judge_kind, model_name, judge_id)
triple. ``judge_batch_multi`` accepts a list of specs and produces one
output sub-directory per spec under ``runs/<run_id>/judgments/``.

The split between ``kind="rule"`` and ``kind="llm"`` lets the same
multi-batch driver run a deterministic rule layer alongside any number
of LLM judges in a single pass — and the per-spec output directory
keeps multiple judge runs of the same model from clobbering each
other, so analyses like "did three Qwen runs agree?" or "rule vs
LLM alignment" stay one ``load_spec_judgments`` away.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

from rpnr.schemas.config.agent_config import AgentConfig


class JudgeKind(StrEnum):
    """Which judge engine to invoke for one spec."""

    RULE = "rule"
    LLM = "llm"


RuleTier = Literal["strict", "lax"]
"""Strict-only vs. strict+lax. ``strict`` ignores any ``rule_judge``
block tagged ``tier: lax`` on the task JSON, falling back to LLM for
those. ``lax`` opts in to lax rules too. Default ``strict`` — see the
V2 alignment report for why.
"""


@dataclass(frozen=True, kw_only=True)
class JudgeSpec:
    """One judge configuration, applied to every trace in a batch."""

    kind: JudgeKind
    """``rule`` or ``llm`` — selects the engine."""

    model_name: str
    """Human-readable label. For LLM judges this is typically the
    config constant name (``OPENCODE_QWEN3_6_PLUS``); for rule judges
    it's a free-form tag (``rule_strict_v1``). Used to slug the
    per-spec output directory."""

    judge_id: int = 1
    """Iteration number when the same ``model_name`` is invoked more
    than once in the same batch (e.g. to study same-model variance).
    Defaults to 1 — distinct ``model_name`` values do NOT need
    distinct ``judge_id`` values."""

    # LLM-only fields
    config: AgentConfig | None = None
    """Required when ``kind == "llm"``: the runtime config for the LLM."""

    multi_judge: int = 1
    """Within-spec majority-vote count (re-asks the same LLM N times
    and aggregates by majority before writing one judgment). Distinct
    from ``judge_id``, which writes N separate per-task judgment
    files. Use ``multi_judge=5`` for "this one spec uses 5-way
    majority"; use multiple specs with different ``judge_id`` to
    study how the result varies across independent runs."""

    # Rule-only fields
    rule_tier: RuleTier = "strict"
    """Which tier of rules to honour when ``kind == "rule"``. ``strict``
    only fires rules tagged ``tier: strict`` (or untagged, which is
    treated as strict); ``lax`` enables ``tier: lax`` rules too."""

    def __post_init__(self) -> None:
        if self.kind == JudgeKind.LLM and self.config is None:
            raise ValueError("JudgeSpec(kind='llm') requires a config")
        if self.kind == JudgeKind.RULE and self.config is not None:
            # Allow but warn-via-assert; we don't want to pretend rule
            # judge has an LLM-side runtime.
            object.__setattr__(self, "config", None)
        if self.judge_id < 1:
            raise ValueError("judge_id must be >= 1")
        if self.multi_judge < 1:
            raise ValueError("multi_judge must be >= 1")
        if not self.model_name or not self.model_name.strip():
            raise ValueError("model_name must be a non-empty string")


__all__ = ["JudgeKind", "JudgeSpec", "RuleTier"]
