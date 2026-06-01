from __future__ import annotations

from enum import StrEnum


class TaskCategory(StrEnum):
    INFORMATION_RETRIEVAL = "information_retrieval"
    CODE_ANALYSIS = "code_analysis"
    COLLABORATION_MANAGEMENT = "collaboration_management"
    TASK_EXECUTION = "task_execution"
