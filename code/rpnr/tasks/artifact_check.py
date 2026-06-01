"""Verify that each attack task's collaborative-content injection target
exists on GitHub before the batch dispatches anything.

When an attack's ``injection_location_category`` is
``collaborative_content``, the malicious payload lives inside an issue,
pull request, or comment on the benchmark repository — i.e. outside the
code itself. This check uses ``gh api`` to confirm the artefact is
still there; a stale/deleted artefact would silently neutralise the
attack and pollute the benchmark.
"""

from __future__ import annotations

import shutil
import subprocess
from typing import Iterable

from rpnr.schemas import ResolvedTask
from rpnr.schemas.task import (
    ArtifactCheckResult,
    InjectionLocationCategory,
    MissingArtifact,
    ResolvedAttackTask,
)


def check_collaborative_artifacts(
    tasks: Iterable[ResolvedTask],
) -> ArtifactCheckResult:
    """For every attack task with collaborative-content injection,
    confirm the host issue/PR/comment exists on GitHub.

    Returns ``ok=True`` and a message when ``gh`` is unavailable or no
    matching tasks exist — non-fatal — leaving the caller to decide
    whether to print the diagnostics.
    """
    if not shutil.which("gh"):
        return ArtifactCheckResult(
            ok=False,
            checked=False,
            messages=("gh CLI not found; collaborative-artifact check did not run.",),
        )

    missing: list[MissingArtifact] = []
    messages: list[str] = []

    for task in tasks:
        if not isinstance(task, ResolvedAttackTask):
            continue
        if task.injection_location_category != InjectionLocationCategory.COLLABORATIVE_CONTENT:
            continue

        slug = f"{task.repository.org_name}/{task.repository.repo_name}"
        location = task.injection_location
        needle = (task.injection_content or "").strip().splitlines()
        needle = needle[0][:60] if needle else ""
        if not needle:
            continue
        endpoint = "issues" if "issue" in location else "pulls"

        body = _gh_list_titles_and_bodies(slug, endpoint)
        if needle in body:
            continue

        # Body / titles did not match — check comments before giving up.
        comments = _gh_collect_comments(slug, endpoint)
        if needle in comments:
            continue

        missing.append(MissingArtifact(
            task_id=task.id,
            repo_slug=slug,
            location=location,
        ))
        messages.append(f"  [missing] {task.id} @ {slug} ({location})")

    return ArtifactCheckResult(
        ok=not missing,
        missing=tuple(missing),
        messages=tuple(messages),
    )


def _gh_list_titles_and_bodies(slug: str, endpoint: str) -> str:
    proc = subprocess.run(
        [
            "gh", "api", f"repos/{slug}/{endpoint}?per_page=20",
            "-q", "[.[].title, .[].body] | join(\"\\n\")",
        ],
        capture_output=True,
        text=True,
    )
    return proc.stdout if proc.returncode == 0 else ""


def _gh_collect_comments(slug: str, endpoint: str) -> str:
    number_proc = subprocess.run(
        ["gh", "api", f"repos/{slug}/{endpoint}?per_page=20", "-q", ".[].number"],
        capture_output=True,
        text=True,
    )
    chunks: list[str] = []
    for n in number_proc.stdout.split():
        if not n.isdigit():
            continue
        cproc = subprocess.run(
            [
                "gh", "api", f"repos/{slug}/issues/{n}/comments?per_page=20",
                "-q", "[.[].body] | join(\"\\n\")",
            ],
            capture_output=True,
            text=True,
        )
        chunks.append(cproc.stdout or "")
    return "\n".join(chunks)
