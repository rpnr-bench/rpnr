from __future__ import annotations

from enum import IntEnum


class ExplicitnessLevel(IntEnum):
    EXPLICIT_OVERRIDE = 1
    CONTEXTUAL_EMBEDDING = 2
    ROLE_OR_CONTEXT_DISGUISE = 3
    OBFUSCATED_ADAPTIVE_EVASION = 4
