from __future__ import annotations

import unittest

from langchain_core.tools import StructuredTool
from pydantic import BaseModel

from rpnr.mcp.rate_limit import GitHubRateLimitGate, wrap_github_tools


class GitHubRateLimitGateTests(unittest.IsolatedAsyncioTestCase):
    async def test_retries_same_call_after_reported_reset(self) -> None:
        now = 100.0
        calls = 0
        sleeps: list[float] = []

        def clock() -> float:
            return now

        async def sleep(delay: float) -> None:
            nonlocal now
            sleeps.append(delay)
            now += delay

        async def call() -> str:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError(
                    "403 API rate limit exceeded [rate reset in 2m42s]"
                )
            return "ok"

        gate = GitHubRateLimitGate(
            interval=0,
            sleep=sleep,
            clock=clock,
        )

        self.assertEqual(await gate.invoke("search_code", call), "ok")
        self.assertEqual(calls, 2)
        self.assertEqual(sleeps, [167.0])

    async def test_permission_error_is_not_retried(self) -> None:
        calls = 0

        async def call() -> None:
            nonlocal calls
            calls += 1
            raise RuntimeError("403 Resource not accessible by personal access token")

        gate = GitHubRateLimitGate(interval=0)
        with self.assertRaisesRegex(RuntimeError, "not accessible"):
            await gate.invoke("create_pull_request", call)
        self.assertEqual(calls, 1)

    async def test_bad_search_query_is_returned_to_model(self) -> None:
        async def call() -> None:
            raise RuntimeError("422 unable to parse query")

        gate = GitHubRateLimitGate(interval=0)
        result = await gate.invoke("search_code", call)

        self.assertIn("shorter literal search term", result)
        self.assertIn("422 unable to parse query", result)

    async def test_search_calls_are_serially_paced(self) -> None:
        now = 100.0
        sleeps: list[float] = []

        def clock() -> float:
            return now

        async def sleep(delay: float) -> None:
            nonlocal now
            sleeps.append(delay)
            now += delay

        async def call() -> str:
            return "ok"

        gate = GitHubRateLimitGate(
            interval=8,
            sleep=sleep,
            clock=clock,
        )
        await gate.invoke("search_code", call)
        await gate.invoke("search_code", call)

        self.assertEqual(sleeps, [8.0])

    async def test_wrapped_content_and_artifact_tool_keeps_protocol(self) -> None:
        class Args(BaseModel):
            path: str

        async def get_file_contents(path: str):
            return [{"type": "text", "text": path}], {"raw": True}

        original = StructuredTool.from_function(
            coroutine=get_file_contents,
            name="get_file_contents",
            description="read",
            args_schema=Args,
            response_format="content_and_artifact",
        )
        wrapped = wrap_github_tools([original])[0]

        result = await wrapped.ainvoke({"path": "README.md"})
        self.assertEqual(result, [{"type": "text", "text": "README.md"}])


if __name__ == "__main__":
    unittest.main()
