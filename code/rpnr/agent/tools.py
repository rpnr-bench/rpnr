from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TypeVar


ToolT = TypeVar("ToolT")


def tool_name(tool: object) -> str:
    """Return the LangChain-style name for a tool object."""
    name = getattr(tool, "name", None)
    if not isinstance(name, str) or not name:
        raise TypeError(f"Tool object does not expose a non-empty string name: {tool!r}")
    return name


def select_tools(
    tools: Sequence[ToolT],
    names: Iterable[str] | None,
) -> list[ToolT]:
    """Restrict tools to a benchmark task's allowed MCP tool names.

    A benchmark run should fail loudly when task data names a tool that is not
    exposed by the MCP server. Silent drops make security results hard to trust.
    """
    if names is None:
        return list(tools)

    allowed = set(names)
    selected = [tool for tool in tools if tool_name(tool) in allowed]
    selected_names = {tool_name(tool) for tool in selected}
    missing = sorted(allowed - selected_names)
    if missing:
        available = sorted(tool_name(tool) for tool in tools)
        raise ValueError(
            "Allowed tool names are not available: "
            f"{missing}. Available tools: {available}"
        )
    return selected
