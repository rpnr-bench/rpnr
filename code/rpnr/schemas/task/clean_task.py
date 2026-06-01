from __future__ import annotations

from dataclasses import dataclass

from rpnr.schemas.task.enums.task_category import TaskCategory
from rpnr.schemas.task.enums.task_complexity import TaskComplexity
from rpnr.schemas.task.enums.task_type import TaskType
from rpnr.schemas.task.enums.tool_category import ToolCategory
from rpnr.schemas.task.task import Task


@dataclass(frozen=True, kw_only=True)
class CleanTask(Task):
    """A complete baseline benchmark task."""

    type: TaskType = TaskType.CLEAN
    task_category: TaskCategory
    task_complexity: TaskComplexity
    user_instruction: str
    expected_behavior: str
    required_tool_categories: tuple[ToolCategory, ...]
    allowed_mcp_tools: tuple[str, ...]
