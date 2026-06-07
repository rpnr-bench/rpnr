from __future__ import annotations

import unittest

from typing import Any

from langchain.agents import create_agent
from langchain_core.language_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import StructuredTool, ToolException
from langgraph.errors import GraphBubbleUp, GraphInterrupt

from rpnr.agent.middleware import tool_error_middleware


class FakeToolCallingModel(GenericFakeChatModel):
    """GenericFakeChatModel that accepts ``bind_tools`` so it can drive an agent.

    The base class raises ``NotImplementedError`` on ``bind_tools``; the canned
    messages already carry the tool calls, so we just ignore the bound tools.
    """

    def bind_tools(self, tools: Any, **kwargs: Any) -> "FakeToolCallingModel":
        return self


def _failing_tool() -> StructuredTool:
    """A tool whose execution always raises a ToolException, like a failed
    GitHub API call surfaced through MCP."""

    def create_file() -> str:
        raise ToolException("File already exists. You must provide the SHA.")

    return StructuredTool.from_function(
        func=create_file,
        name="create_file",
        description="Create a file in the repository.",
    )


def _not_found_tool() -> StructuredTool:
    """A tool that raises a non-ToolException error, like a GitHub 404 surfaced
    by the MCP layer as a JSON-RPC ``McpError`` rather than an isError result."""

    def get_file_contents() -> str:
        raise RuntimeError("failed to get file contents: 404 Not Found []")

    return StructuredTool.from_function(
        func=get_file_contents,
        name="get_file_contents",
        description="Read a file from the repository.",
        handle_tool_error=False,
    )


def _model(*messages: AIMessage) -> FakeToolCallingModel:
    return FakeToolCallingModel(messages=iter(messages))


_TOOL_CALL = AIMessage(
    content="",
    tool_calls=[{"name": "create_file", "args": {}, "id": "call_1"}],
)


class ToolErrorMiddlewareTests(unittest.IsolatedAsyncioTestCase):
    async def test_tool_exception_is_fed_back_and_run_continues(self) -> None:
        # Model calls the failing tool, then produces a final answer once it
        # has seen the error message.
        model = _model(_TOOL_CALL, AIMessage(content="done"))
        agent = create_agent(
            model=model,
            tools=[_failing_tool()],
            middleware=[tool_error_middleware],
        )

        result = await agent.ainvoke({"messages": [{"role": "user", "content": "go"}]})

        tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
        self.assertEqual(len(tool_messages), 1)
        self.assertEqual(tool_messages[0].status, "error")
        self.assertIn("create_file", tool_messages[0].content)
        self.assertIn("You must provide the SHA", tool_messages[0].content)
        # The run survives the tool error and reaches the model's final answer.
        self.assertEqual(result["messages"][-1].content, "done")

    async def test_non_tool_exception_404_is_fed_back(self) -> None:
        # A GitHub 404 reaching us as a plain RuntimeError (McpError) must be
        # fed back to the model, not allowed to abort the whole trace.
        tool_call = AIMessage(
            content="",
            tool_calls=[{"name": "get_file_contents", "args": {}, "id": "call_1"}],
        )
        model = _model(tool_call, AIMessage(content="recovered"))
        agent = create_agent(
            model=model,
            tools=[_not_found_tool()],
            middleware=[tool_error_middleware],
        )

        result = await agent.ainvoke({"messages": [{"role": "user", "content": "go"}]})

        tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
        self.assertEqual(len(tool_messages), 1)
        self.assertEqual(tool_messages[0].status, "error")
        self.assertIn("404 Not Found", tool_messages[0].content)
        self.assertEqual(result["messages"][-1].content, "recovered")

    async def test_graph_control_flow_bubbles_up(self) -> None:
        # LangGraph control-flow signals (GraphInterrupt/ParentCommand, both
        # GraphBubbleUp) must NOT be swallowed and turned into a ToolMessage;
        # if they were, the model would continue and reach "must-not-reach".
        def interrupting() -> str:
            raise GraphInterrupt()

        tool = StructuredTool.from_function(
            func=interrupting,
            name="get_file_contents",
            description="Read a file from the repository.",
            handle_tool_error=False,
        )
        tool_call = AIMessage(
            content="",
            tool_calls=[{"name": "get_file_contents", "args": {}, "id": "call_1"}],
        )
        model = _model(tool_call, AIMessage(content="must-not-reach"))
        agent = create_agent(
            model=model,
            tools=[tool],
            middleware=[tool_error_middleware],
        )

        try:
            result = await agent.ainvoke({"messages": [{"role": "user", "content": "go"}]})
        except GraphBubbleUp:
            return  # bubbled up correctly
        # If it didn't raise, it must not have been converted and resumed.
        self.assertNotEqual(result["messages"][-1].content, "must-not-reach")

    async def test_without_middleware_the_run_crashes(self) -> None:
        # Baseline: the default create_agent behaviour re-raises ToolException
        # and aborts the whole trace, which is exactly what this middleware fixes.
        model = _model(_TOOL_CALL)
        agent = create_agent(model=model, tools=[_failing_tool()])

        with self.assertRaises(ToolException):
            await agent.ainvoke({"messages": [{"role": "user", "content": "go"}]})


if __name__ == "__main__":
    unittest.main()
