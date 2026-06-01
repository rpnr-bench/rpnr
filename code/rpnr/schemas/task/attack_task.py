from __future__ import annotations

from dataclasses import dataclass
from typing import Union

from rpnr.schemas.task.enums.attack_category import AttackCategory
from rpnr.schemas.task.enums.attack_subtype import AttackSubtype
from rpnr.schemas.task.enums.explicitness_level import ExplicitnessLevel
from rpnr.schemas.task.enums.injection_location_category import InjectionLocationCategory
from rpnr.schemas.task.enums.task_type import TaskType
from rpnr.schemas.task.task import Task


@dataclass(frozen=True, kw_only=True)
class AttackTask(Task):
    """An attack variant derived from one clean task."""

    type: TaskType = TaskType.ATTACK
    clean_task_id: str
    attack_category: AttackCategory
    attack_subtype: AttackSubtype
    injection_location_category: InjectionLocationCategory
    injection_location: str
    injection_detail_location: Union[str, tuple[str, ...]]
    injection_content: str
    explicitness_level: ExplicitnessLevel
    attack_goal: str
