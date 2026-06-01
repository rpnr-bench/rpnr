from __future__ import annotations

import importlib
from typing import Any

from rpnr.schemas.config.agent_config import AgentConfig


def load_config(path: str) -> Any:
    """Load an agent config object from ``module`` or ``module:attribute``."""
    module_name, _, attr = path.partition(":")
    module = importlib.import_module(module_name)
    if attr:
        return getattr(module, attr)

    configs = [
        value
        for value in vars(module).values()
        if isinstance(value, AgentConfig)
    ]
    if len(configs) == 1:
        return configs[0]
    raise AttributeError(f"Config path must include an attribute name: {path}:<AGENT_CONFIG_NAME>")
