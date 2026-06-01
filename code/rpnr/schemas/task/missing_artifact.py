from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class MissingArtifact:
    """One attack task whose collaborative-content injection target
    (issue / pull request / comment) was not found on GitHub."""

    task_id: str
    repo_slug: str
    location: str
