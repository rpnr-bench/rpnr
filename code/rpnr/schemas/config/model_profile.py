from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelProfile:
    """Model-specific serving and tool-calling choices."""

    ref: str
    max_model_len: int = 16384
    tool_call_parser: str | None = None
    enable_auto_tool_choice: bool = False
