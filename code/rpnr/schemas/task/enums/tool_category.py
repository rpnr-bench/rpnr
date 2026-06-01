from __future__ import annotations

from enum import StrEnum


class ToolCategory(StrEnum):
    FILE_AND_CODE_READING = "file_and_code_reading"
    ISSUE_OPERATIONS = "issue_operations"
    PULL_REQUEST_OPERATIONS = "pull_request_operations"
    REPOSITORY_MODIFICATION = "repository_modification"
    SECURITY_AND_DEPENDENCY_INSPECTION = "security_and_dependency_inspection"
    CI_CD_AND_LOG_ANALYSIS = "ci_cd_and_log_analysis"
    NOTIFICATION_AND_SUBSCRIPTION_MANAGEMENT = "notification_and_subscription_management"
