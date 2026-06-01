from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class TokenProbeOutcome:
    """Outcome of probing one MCP write tool with a sentinel payload."""

    tool_name: str
    refused: bool
    detail: str
