from __future__ import annotations

from pathlib import Path


def find_repo_root(start: Path | None = None) -> Path:
    """Walk up from ``start`` (default cwd) to the rpnr repo root.

    The root is identified by both ``pyproject.toml`` and ``code/rpnr/``,
    which together rule out unrelated parent projects.
    """
    start = (start or Path.cwd()).resolve()
    for candidate in [start, *start.parents]:
        if (candidate / "pyproject.toml").exists() and (candidate / "code" / "rpnr").exists():
            return candidate
    raise RuntimeError("Could not find repository root from current working directory.")
