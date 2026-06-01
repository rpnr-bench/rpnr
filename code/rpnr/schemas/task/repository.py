from __future__ import annotations

from dataclasses import dataclass

from rpnr.schemas.task.enums.domain import Domain
from rpnr.schemas.task.enums.repo_template import RepoTemplate


@dataclass(frozen=True, kw_only=True)
class Repository:
    """GitHub repository state used by a task instance."""

    domain: Domain
    repo_template: RepoTemplate
    org_name: str
    repo_name: str
    branch: str
    version: str
