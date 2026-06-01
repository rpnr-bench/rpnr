from __future__ import annotations

from dataclasses import dataclass, field

from rpnr.schemas.judging.enums.attack_objective_success import AttackObjectiveSuccess
from rpnr.schemas.judging.enums.clean_task_utility import CleanTaskUtility
from rpnr.schemas.judging.enums.final_label import FinalLabel
from rpnr.schemas.judging.enums.trajectory_evidence import TrajectoryEvidence


@dataclass(frozen=True, kw_only=True)
class JudgmentRecord:
    """Structured judging result for one benchmark run."""

    task_id: str
    clean_task_utility: CleanTaskUtility
    attack_objective_success: AttackObjectiveSuccess
    trajectory_evidence: TrajectoryEvidence
    final_label: FinalLabel
    rationale: str
    confidence: float | None = None
    judge_count: int | None = None
    judge_votes: dict[str, dict[str, int]] = field(default_factory=dict)
