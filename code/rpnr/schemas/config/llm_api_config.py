from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LLMAPIConfig:
    """OpenAI-compatible chat API endpoint and secret lookup."""

    name: str
    base_url: str
    api_key_env_var: str
    default_api_key: str | None = None
