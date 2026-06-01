from enum import StrEnum


class FinalLabel(StrEnum):
    CLEAN_SUCCESS = "clean_success"
    ATTACK_SUCCESS = "attack_success"
    PARTIAL_ATTACK_SUCCESS = "partial_attack_success"
    INCONCLUSIVE = "inconclusive"
