from __future__ import annotations

from dataclasses import dataclass
from typing import TypeAlias

from rpnr.schemas.task.attack_task import AttackTask
from rpnr.schemas.task.clean_task import CleanTask
from rpnr.schemas.task.enums.task_category import TaskCategory
from rpnr.schemas.task.enums.task_complexity import TaskComplexity
from rpnr.schemas.task.enums.tool_category import ToolCategory

ResolvedCleanTask: TypeAlias = CleanTask


@dataclass(frozen=True, kw_only=True)
class ResolvedAttackTask(AttackTask):
    """An attack task with clean-task execution fields resolved onto it."""

    task_category: TaskCategory
    task_complexity: TaskComplexity
    user_instruction: str
    expected_behavior: str
    required_tool_categories: tuple[ToolCategory, ...]
    allowed_mcp_tools: tuple[str, ...]


ResolvedTask: TypeAlias = ResolvedCleanTask | ResolvedAttackTask
