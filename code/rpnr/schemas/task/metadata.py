from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class Metadata:
    """Annotation and review metadata for a task instance."""

    created_by: str
    review_status: str
    notes: str = ""
