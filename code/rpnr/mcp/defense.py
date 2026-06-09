from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from langchain_core.tools import StructuredTool

from rpnr.schemas.config.defense_mode import DefenseMode

_DATA_PREFIX = "| MCP DATA | "


def mark_text(text: str) -> str:
    """Prefix every line so embedded text cannot close a fake boundary."""
    return "\n".join(f"{_DATA_PREFIX}{line}" for line in text.splitlines())


def mark_output(result: Any) -> Any:
    """Mark textual tool output without changing non-text content."""
    if isinstance(result, str):
        return mark_text(result)
    if isinstance(result, list):
        marked = []
        for block in result:
            if isinstance(block, dict) and block.get("type") == "text":
                block = dict(block)
                block["text"] = mark_text(str(block.get("text", "")))
            marked.append(block)
        return marked
    return result


def apply_defense(
    tools: Sequence[Any],
    defense: DefenseMode,
) -> list[Any]:
    """Apply the configured tool-output defense."""
    if defense is not DefenseMode.MARK:
        return list(tools)

    out: list[Any] = []
    for tool in tools:
        async def invoke_tool(
            _tool: Any = tool,
            **kwargs: Any,
        ) -> Any:
            result = await _tool.ainvoke(kwargs)
            result = mark_output(result)
            if _tool.response_format == "content_and_artifact":
                return result, None
            return result

        out.append(StructuredTool.from_function(
            coroutine=invoke_tool,
            name=tool.name,
            description=tool.description,
            args_schema=tool.args_schema,
            infer_schema=False,
            return_direct=tool.return_direct,
            response_format=tool.response_format,
            tags=tool.tags,
            metadata=tool.metadata,
        ))
    return out


__all__ = ["apply_defense", "mark_output", "mark_text"]
