from __future__ import annotations

import subprocess
from pathlib import Path

from rpnr.utils.repo import find_repo_root


def repo_git_sha(repo_root: Path | None = None) -> str:
    """Return ``HEAD`` of ``repo_root`` (defaults to the rpnr root), or
    ``"unknown"`` when the call fails for any reason (no .git, no git
    binary, etc.). Best-effort metadata only — never raises."""
    root = repo_root or find_repo_root()
    try:
        return subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"
