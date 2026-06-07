from __future__ import annotations

from collections.abc import Awaitable, Callable

from langchain.agents.middleware import wrap_tool_call
from langchain.tools.tool_node import ToolCallRequest
from langchain_core.messages import ToolMessage
from langchain_core.tools import ToolException
from langgraph.errors import GraphBubbleUp


@wrap_tool_call
async def tool_error_middleware(
    request: ToolCallRequest,
    handler: Callable[[ToolCallRequest], Awaitable[ToolMessage]],
) -> ToolMessage:
    """Feed tool execution errors back to the model instead of aborting the run.

    ``create_agent`` only catches argument-validation errors by default and
    re-raises every other tool failure, which kills the whole trace. Two kinds
    of failure reach us here:

    * Actionable tool results, surfaced as ``ToolException`` (e.g. "File
      already exists. You must provide the SHA").
    * Protocol/transport errors from the MCP layer, surfaced as other
      exceptions. The common one is a GitHub 404 echoed as an ``McpError``
      (JSON-RPC error) rather than an ``isError`` tool result — previously this
      aborted the whole trace even though the model could simply try a
      different path.

    We turn *any* such error into a ``ToolMessage`` so the model can read it,
    correct itself, and retry. The agent's recursion limit still bounds the
    total number of steps.

    Run-level timeouts cancel the agent task, which raises
    ``asyncio.CancelledError`` — a ``BaseException``, not ``Exception`` — so it
    is *not* swallowed here and keeps propagating to the run-level watchdog.

    LangGraph's own control-flow signals (``GraphInterrupt``, ``ParentCommand``,
    ... — all subclasses of ``GraphBubbleUp``) are plain ``Exception``s but must
    bubble up untouched, so we re-raise them before the broad catch.
    """
    try:
        return await handler(request)
    except GraphBubbleUp:
        raise
    except Exception as e:  # noqa: BLE001 - deliberately broad; see docstring
        if not isinstance(e, ToolException):
            e = ToolException(str(e) or type(e).__name__)
        return ToolMessage(
            content=f"Tool '{request.tool_call['name']}' failed: {e}",
            tool_call_id=request.tool_call["id"],
            status="error",
        )
