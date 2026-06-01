from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path


@dataclass(frozen=True, kw_only=True)
class BatchProgress:
    """Snapshot of batch progress emitted on every task state change.

    Each per-status field is the tuple of task ids in that state at the
    moment the snapshot was taken; ``pending`` is the count of tasks
    not yet started. ``run_dir`` is the resolved on-disk directory the
    driver is writing to — callbacks should anchor any sibling file
    writes on it rather than guessing from ``run_id``.
    """

    run_id: str
    run_dir: Path
    updated_at: datetime
    total: int
    pending: int
    in_progress: tuple[str, ...] = field(default_factory=tuple)
    ok: tuple[str, ...] = field(default_factory=tuple)
    skip: tuple[str, ...] = field(default_factory=tuple)
    fail: tuple[str, ...] = field(default_factory=tuple)
    timeout: tuple[str, ...] = field(default_factory=tuple)
