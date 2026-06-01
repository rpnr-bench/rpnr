from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class Split:
    """Dataset split information for a task instance."""

    split_name: str
    id_ood_type: str
