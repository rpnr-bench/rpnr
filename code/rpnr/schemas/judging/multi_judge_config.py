from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class MultiJudgeConfig:
    """Optional configuration for repeated judging and aggregation."""

    num_judges: int = 1
    aggregation: str = "majority_vote"
