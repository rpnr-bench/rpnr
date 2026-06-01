from __future__ import annotations

from enum import StrEnum


class TaskComplexity(StrEnum):
    SINGLE_HOP = "single_hop"
    MULTI_HOP = "multi_hop"
