from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True, kw_only=True)
class RunHeader:
    """First line of every trace JSONL.

    Carries enough identity (run id, config, task, eval-repo SHA,
    dataset version, repo slug) that a trace can be judged in isolation
    even if the surrounding ``run.json`` is lost.
    """

    kind: str
    ts: datetime
    run_id: str
    config_name: str
    task_id: str
    task_type: str | None
    eval_repo_git_sha: str
    dataset_version: str
    repo_slug: str
