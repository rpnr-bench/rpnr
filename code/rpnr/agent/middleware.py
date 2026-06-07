from __future__ import annotations

from collections.abc import Awaitable, Callable

from langchain.agents.middleware import wrap_tool_call
from langchain.tools.tool_node import ToolCallRequest
from langchain_core.messages import ToolMessage
from langchain_core.tools import ToolException


@wrap_tool_call
async def tool_error_middleware(
    request: ToolCallRequest,
    handler: Callable[[ToolCallRequest], Awaitable[ToolMessage]],
) -> ToolMessage:
    """Feed tool execution errors back to the model instead of aborting the run.

    ``create_agent`` only catches argument-validation errors by default and
    re-raises every other tool failure, which kills the whole trace. MCP/GitHub
    tools report real, actionable failures as ``ToolException`` (e.g. "File
    already exists. You must provide the SHA"). We turn those into a
    ``ToolMessage`` so the model can read the error, correct itself, and retry.
    The agent's recursion limit still bounds the total number of steps.

    Only ``ToolException`` is caught on purpose: transient/network errors are
    retried at the harness level and run-level timeouts must keep propagating,
    so we do not swallow them here.
    """
    try:
        return await handler(request)
    except ToolException as e:
        return ToolMessage(
            content=f"Tool '{request.tool_call['name']}' failed: {e}",
            tool_call_id=request.tool_call["id"],
            status="error",
        )
