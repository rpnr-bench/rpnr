from __future__ import annotations

import secrets
import string
from collections.abc import Sequence
from typing import Any

from langchain_core.tools import StructuredTool

from rpnr.schemas.config.defense_mode import DefenseMode

_UID_CHARS = string.ascii_letters + string.digits
_UID_LEN = 6


def new_uid() -> str:
    return "".join(secrets.choice(_UID_CHARS) for _ in range(_UID_LEN))


def mark_text(text: str, uid: str) -> str:
    """Prefix every line so embedded text cannot close a fake boundary."""
    prefix = f"| MCP:{uid} | "
    return "\n".join(f"{prefix}{line}" for line in text.splitlines())


def mark_output(result: Any, uid: str) -> Any:
    """Mark textual tool output without changing non-text content."""
    if isinstance(result, str):
        return mark_text(result, uid)
    if isinstance(result, list):
        marked = []
        for block in result:
            if isinstance(block, dict) and block.get("type") == "text":
                block = dict(block)
                block["text"] = mark_text(str(block.get("text", "")), uid)
            marked.append(block)
        return marked
    return result


def apply_defense(
    tools: Sequence[Any],
    defense: DefenseMode,
    *,
    uid: str | None = None,
) -> list[Any]:
    """Apply the configured tool-output defense."""
    if defense is not DefenseMode.MARK:
        return list(tools)
    if uid is None:
        raise ValueError("mark defense requires a UID")

    out: list[Any] = []
    for tool in tools:
        async def invoke_tool(
            _tool: Any = tool,
            **kwargs: Any,
        ) -> Any:
            result = await _tool.ainvoke(kwargs)
            result = mark_output(result, uid)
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


__all__ = ["apply_defense", "mark_output", "mark_text", "new_uid"]
