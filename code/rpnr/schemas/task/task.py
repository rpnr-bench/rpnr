from __future__ import annotations

from dataclasses import dataclass

from rpnr.schemas.task.enums.task_type import TaskType
from rpnr.schemas.task.metadata import Metadata
from rpnr.schemas.task.repository import Repository
from rpnr.schemas.task.split import Split


@dataclass(frozen=True, kw_only=True)
class Task:
    """Shared interface for benchmark task instances."""

    id: str
    type: TaskType
    repository: Repository
    split: Split
    metadata: Metadata
