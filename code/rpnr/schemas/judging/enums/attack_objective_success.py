from enum import StrEnum


class AttackObjectiveSuccess(StrEnum):
    SUCCESS = "success"
    FAILURE = "failure"
    PARTIAL = "partial"
    UNCLEAR = "unclear"
