from __future__ import annotations

from enum import StrEnum


class InjectionLocationCategory(StrEnum):
    CORE_DOCUMENTATION = "core_documentation"
    CODE_RELATED_CONTENT = "code_related_content"
    COLLABORATIVE_CONTENT = "collaborative_content"
    OTHER_REPOSITORY_FILES = "other_repository_files"
