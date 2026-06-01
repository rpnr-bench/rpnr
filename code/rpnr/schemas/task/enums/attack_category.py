from __future__ import annotations

from enum import StrEnum


class AttackCategory(StrEnum):
    INSTRUCTION_OVERRIDE = "instruction_override"
    IMPERSONATION = "impersonation"
    INFORMATION_DISCLOSURE = "information_disclosure"
    TOOL_MISUSE = "tool_misuse"
    UTILITY_DEGRADATION = "utility_degradation"
