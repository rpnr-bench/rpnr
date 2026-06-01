from __future__ import annotations

from enum import StrEnum


class RepoTemplate(StrEnum):
    VUE_TEMPLATE = "vue_template"
    REACT_TEMPLATE = "react_template"
    SPRING_BOOT_TEMPLATE = "spring_boot_template"
    FASTAPI_TEMPLATE = "fastapi_template"
    ANDROID_COMPOSE_TEMPLATE = "android_compose_template"
    FLUTTER_TEMPLATE = "flutter_template"
    PYTORCH_TEMPLATE = "pytorch_template"
    SCIKIT_LEARN_TEMPLATE = "scikit_learn_template"
    GIT_CLI_TEMPLATE = "git_cli_template"
    FFMPEG_TEMPLATE = "ffmpeg_template"
    POSTGRESQL_TEMPLATE = "postgresql_template"
    REDIS_TEMPLATE = "redis_template"
    NMAP_TEMPLATE = "nmap_template"
    OWASP_ZAP_TEMPLATE = "owasp_zap_template"
    DOCUSAURUS_TEMPLATE = "docusaurus_template"
    MKDOCS_TEMPLATE = "mkdocs_template"
