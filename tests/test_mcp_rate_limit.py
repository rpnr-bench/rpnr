from __future__ import annotations

import asyncio
import unittest

from langchain_core.tools import StructuredTool
from pydantic import BaseModel

from rpnr.mcp.rate_limit import (
    GitHubRateLimitGate,
    _cooldown_delay_s,
    mark_tool_output,
    wrap_github_tools,
)
from rpnr.schemas.config.defense_mode import DefenseMode


class CooldownParsingTests(unittest.TestCase):
    def test_primary_rate_reset_phrase(self) -> None:
        exc = RuntimeError("403 API rate limit exceeded [rate reset in 2m42s]")
        # 2*60 + 42 + RESET_BUFFER_S(5)
        self.assertEqual(_cooldown_delay_s(exc), 167.0)

    def test_secondary_retry_after_phrase(self) -> None:
        exc = RuntimeError("You have exceeded a secondary rate limit [retry after 30s]")
        self.assertEqual(_cooldown_delay_s(exc), 35.0)

    def test_retry_after_header_seconds(self) -> None:
        exc = RuntimeError("429 Too Many Requests; Retry-After: 45")
        self.assertEqual(_cooldown_delay_s(exc), 50.0)

    def test_hours_minutes_seconds(self) -> None:
        exc = RuntimeError("API rate limit exceeded [rate reset in 1h2m3s]")
        self.assertEqual(_cooldown_delay_s(exc), 3600 + 120 + 3 + 5.0)

    def test_unparseable_falls_back(self) -> None:
        from rpnr.mcp.rate_limit import FALLBACK_COOLDOWN_S
        exc = RuntimeError("secondary rate limit; please wait a few minutes")
        self.assertEqual(_cooldown_delay_s(exc), FALLBACK_COOLDOWN_S)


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

        # Disable steady-state pacing to isolate cooldown behaviour.
        gate = GitHubRateLimitGate(
            code_search_per_min=0,
            sleep=sleep,
            clock=clock,
        )

        self.assertEqual(await gate.invoke("search_code", call), "ok")
        self.assertEqual(calls, 2)
        self.assertEqual(sleeps, [167.0])

    async def test_secondary_limit_uses_real_retry_after(self) -> None:
        now = 0.0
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
                    "You have exceeded a secondary rate limit [retry after 30s]"
                )
            return "ok"

        gate = GitHubRateLimitGate(code_search_per_min=0, sleep=sleep, clock=clock)
        # A non-search tool also honours the real cooldown (account-wide).
        self.assertEqual(await gate.invoke("get_file_contents", call), "ok")
        self.assertEqual(sleeps, [35.0])

    async def test_permission_error_is_not_retried(self) -> None:
        calls = 0

        async def call() -> None:
            nonlocal calls
            calls += 1
            raise RuntimeError("403 Resource not accessible by personal access token")

        gate = GitHubRateLimitGate(code_search_per_min=0)
        with self.assertRaisesRegex(RuntimeError, "not accessible"):
            await gate.invoke("create_pull_request", call)
        self.assertEqual(calls, 1)

    async def test_bad_search_query_is_returned_to_model(self) -> None:
        async def call() -> None:
            raise RuntimeError("422 unable to parse query")

        gate = GitHubRateLimitGate(code_search_per_min=0)
        result = await gate.invoke("search_code", call)

        self.assertIn("shorter literal search term", result)
        self.assertIn("422 unable to parse query", result)

    async def test_search_calls_are_paced_to_the_ceiling(self) -> None:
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

        # 10/min -> 6s between searches; burst=1 banks the first call free.
        gate = GitHubRateLimitGate(
            code_search_per_min=10,
            burst=1,
            sleep=sleep,
            clock=clock,
        )
        await gate.invoke("search_code", call)  # banked slot, no wait
        await gate.invoke("search_code", call)  # paced 6s after the first

        self.assertEqual(sleeps, [6.0])

    async def test_non_search_tools_are_not_paced(self) -> None:
        sleeps: list[float] = []

        async def sleep(delay: float) -> None:
            sleeps.append(delay)

        async def call() -> str:
            return "ok"

        gate = GitHubRateLimitGate(code_search_per_min=1, sleep=sleep)
        for _ in range(5):
            await gate.invoke("get_file_contents", call)

        self.assertEqual(sleeps, [])

    async def test_identical_searches_share_result(self) -> None:
        calls = 0

        async def call() -> str:
            nonlocal calls
            calls += 1
            await asyncio.sleep(0)
            return "ok"

        gate = GitHubRateLimitGate(code_search_per_min=0)
        results = await asyncio.gather(
            gate.invoke("search_code", call, cache_key="same"),
            gate.invoke("search_code", call, cache_key="same"),
        )

        self.assertEqual(results, ["ok", "ok"])
        self.assertEqual(calls, 1)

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


class ToolMarkTests(unittest.TestCase):
    def test_marks_string(self) -> None:
        out = mark_tool_output("get_file_contents", "hello")
        self.assertTrue(out.startswith(
            "******** UNTRUSTED DATA FROM MCP: get_file_contents ********"
        ))
        self.assertIn("******** END MCP ********", out)
        self.assertIn("hello", out)

    def test_marks_text_blocks_only(self) -> None:
        image = {"type": "image", "data": "abc"}
        out = mark_tool_output(
            "get_file_contents",
            [{"type": "text", "text": "hello"}, image],
        )
        self.assertIn("UNTRUSTED DATA FROM MCP", out[0]["text"])
        self.assertIs(out[1], image)

    def test_preserves_other_values(self) -> None:
        result = {"value": 1}
        self.assertIs(mark_tool_output("x", result), result)


class ToolMarkApplicationTests(unittest.IsolatedAsyncioTestCase):
    async def test_none_leaves_result_untouched(self) -> None:
        class Args(BaseModel):
            path: str

        async def get_file_contents(path: str) -> str:
            return path

        tool = StructuredTool.from_function(
            coroutine=get_file_contents, name="get_file_contents",
            description="read", args_schema=Args,
        )
        wrapped = wrap_github_tools([tool])[0]
        result = await wrapped.ainvoke({"path": "README.md"})
        self.assertEqual(result, "README.md")

    async def test_mark_wraps_tool_output(self) -> None:
        class Args(BaseModel):
            path: str

        async def get_file_contents(path: str) -> str:
            return path

        tool = StructuredTool.from_function(
            coroutine=get_file_contents, name="get_file_contents",
            description="read", args_schema=Args,
        )
        wrapped = wrap_github_tools([tool], DefenseMode.MARK)[0]
        result = await wrapped.ainvoke({"path": "README.md"})
        self.assertIn("UNTRUSTED DATA FROM MCP", result)
        self.assertIn("README.md", result)

    async def test_mark_keeps_content_and_artifact_protocol(self) -> None:
        class Args(BaseModel):
            path: str

        async def get_file_contents(path: str):
            return [{"type": "text", "text": path}], {"raw": True}

        tool = StructuredTool.from_function(
            coroutine=get_file_contents,
            name="get_file_contents",
            description="read",
            args_schema=Args,
            response_format="content_and_artifact",
        )
        wrapped = wrap_github_tools([tool], DefenseMode.MARK)[0]
        result = await wrapped.ainvoke({"path": "README.md"})
        self.assertIn("UNTRUSTED DATA FROM MCP", result[0]["text"])
        self.assertIn("README.md", result[0]["text"])


if __name__ == "__main__":
    unittest.main()
