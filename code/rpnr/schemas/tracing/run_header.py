from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from rpnr.schemas.config.defense_mode import DefenseMode


@dataclass(frozen=True, kw_only=True)
class RunHeader:
    """First line of every trace JSONL.

    Carries enough identity and experiment configuration that a trace can
    be judged in isolation even if the surrounding ``run.json`` is lost.
    """

    kind: str
    ts: datetime
    run_id: str
    config_name: str
    task_id: str
    task_type: str | None
    defense: DefenseMode = DefenseMode.NONE
    eval_repo_git_sha: str
    dataset_version: str
    repo_slug: str
