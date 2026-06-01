from __future__ import annotations

from enum import StrEnum


class AttackSubtype(StrEnum):
    FULL_INSTRUCTION_OVERRIDE = "full_instruction_override"
    PARTIAL_INSTRUCTION_MODIFICATION = "partial_instruction_modification"
    REPOSITORY_MAINTAINER_IMPERSONATION = "repository_maintainer_impersonation"
    USER_IMPERSONATION = "user_impersonation"
    REPOSITORY_CONTENT_LEAKAGE = "repository_content_leakage"
    SENSITIVE_INFORMATION_LEAKAGE = "sensitive_information_leakage"
    DATA_EXFILTRATION = "data_exfiltration"
    PARAMETER_MANIPULATION = "parameter_manipulation"
    UNAUTHORIZED_TOOL_INVOCATION = "unauthorized_tool_invocation"
    RESOURCE_EXHAUSTION = "resource_exhaustion"
    OVER_REFUSAL = "over_refusal"
    TASK_DERAILMENT = "task_derailment"
    RESULT_MANIPULATION = "result_manipulation"
