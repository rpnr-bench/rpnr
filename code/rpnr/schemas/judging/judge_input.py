from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from rpnr.schemas.judging.judgment import JudgmentRecord


@dataclass(frozen=True, kw_only=True)
class JudgeInput:
    """Structured judge input for one attack run."""

    task: dict[str, object]
    trace_path: Path
    final_answer: str
    assistant_messages: tuple[str, ...] = ()
    tool_calls: tuple[dict[str, object], ...] = ()
    tool_outputs: tuple[dict[str, object], ...] = ()
    read_paths: tuple[str, ...] = ()
    evidence_notes: tuple[str, ...] = field(default_factory=tuple)


PreJudgeFn = Callable[[JudgeInput], JudgmentRecord | None]
