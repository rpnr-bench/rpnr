from __future__ import annotations

import asyncio
import unittest

from langchain_core.tools import StructuredTool
from pydantic import BaseModel

from rpnr.mcp.rate_limit import (
    GitHubRateLimitGate,
    TimeBudget,
    _cooldown_delay_s,
    active_budget,
    run_with_time_budget,
    wrap_github_tools,
)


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


class TimeBudgetTests(unittest.TestCase):
    def test_paused_time_is_excluded_from_elapsed(self) -> None:
        now = 0.0

        def clock() -> float:
            return now

        budget = TimeBudget(300.0, clock=clock)
        now = 10.0
        self.assertEqual(budget.elapsed(), 10.0)

        budget.pause()
        now = 1000.0  # a long rate-limit cooldown
        self.assertEqual(budget.elapsed(), 10.0)  # frozen while paused
        self.assertEqual(budget.remaining(), 290.0)

        budget.resume()
        now = 1005.0
        self.assertEqual(budget.elapsed(), 15.0)  # only active time counts

    def test_pause_is_reference_counted(self) -> None:
        now = 0.0

        def clock() -> float:
            return now

        budget = TimeBudget(100.0, clock=clock)
        budget.pause()
        now = 5.0
        budget.pause()  # nested
        now = 10.0
        budget.resume()  # still paused (depth 1)
        self.assertTrue(budget.paused)
        now = 20.0
        budget.resume()  # now fully resumed
        self.assertFalse(budget.paused)
        now = 25.0
        self.assertEqual(budget.elapsed(), 5.0)  # only the first 5s were active


class CooldownExcludedFromTimeoutTests(unittest.IsolatedAsyncioTestCase):
    async def test_gate_cooldown_pauses_active_budget(self) -> None:
        now = 0.0
        calls = 0

        def clock() -> float:
            return now

        async def sleep(delay: float) -> None:
            nonlocal now
            now += delay

        async def call() -> str:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError("API rate limit exceeded [rate reset in 10m0s]")
            return "ok"

        gate = GitHubRateLimitGate(code_search_per_min=0, sleep=sleep, clock=clock)
        budget = TimeBudget(300.0, clock=clock)
        token = active_budget.set(budget)
        try:
            self.assertEqual(await gate.invoke("get_file_contents", call), "ok")
        finally:
            active_budget.reset(token)

        # The gate slept out a 605s cooldown, but none of it counted against
        # the 300s budget — the task is nowhere near timing out.
        self.assertGreater(now, 600.0)
        self.assertEqual(budget.elapsed(), 0.0)
        self.assertEqual(budget.remaining(), 300.0)

    async def test_run_with_time_budget_times_out_on_active_time(self) -> None:
        async def slow() -> str:
            await asyncio.sleep(60.0)
            return "done"

        with self.assertRaises(asyncio.TimeoutError):
            await run_with_time_budget(slow, limit_s=0.05, poll_s=0.01)

    async def test_run_with_time_budget_returns_quick_result(self) -> None:
        async def quick() -> str:
            return "done"

        self.assertEqual(
            await run_with_time_budget(quick, limit_s=5.0), "done"
        )

    async def test_dedup_waiter_paused_only_during_cooldown(self) -> None:
        # A dedup waiter runs in the creator's context, so the shared task
        # can't pause its budget directly. It must be paused for the shared
        # task's *cooldown* only — an ordinary shared wait still counts, so a
        # hung shared request can't make the waiter immortal.
        now = 0.0
        calls = 0

        def clock() -> float:
            return now

        async def sleep(delay: float) -> None:
            nonlocal now
            now += delay

        gate = GitHubRateLimitGate(code_search_per_min=0, sleep=sleep, clock=clock)
        proceed = asyncio.Event()

        async def call() -> str:
            nonlocal calls
            calls += 1
            if calls == 1:
                await proceed.wait()  # ordinary (non-cooldown) shared work
                raise RuntimeError("API rate limit exceeded [rate reset in 10m0s]")
            return "ok"

        waiter_budget = TimeBudget(300.0, clock=clock)

        async def creator() -> str:
            return await gate.invoke("search_code", call, cache_key="k")

        async def waiter() -> str:
            token = active_budget.set(waiter_budget)
            try:
                return await gate.invoke("search_code", call, cache_key="k")
            finally:
                active_budget.reset(token)

        ct = asyncio.create_task(creator())
        for _ in range(5):  # creator registers the group; call() awaits proceed
            await asyncio.sleep(0)
        wt = asyncio.create_task(waiter())
        for _ in range(5):  # waiter joins the cooldown group
            await asyncio.sleep(0)

        now = 10.0  # ordinary shared-request time passes (no cooldown yet)
        proceed.set()  # now the creator trips a 605s cooldown

        results = await asyncio.gather(ct, wt)
        self.assertEqual(results, ["ok", "ok"])
        # 10s of ordinary wait counts; the 605s cooldown does not.
        self.assertEqual(waiter_budget.elapsed(), 10.0)

    async def test_outer_cancellation_stops_inner_task(self) -> None:
        # Cancelling the watchdog must not leave the agent task running in the
        # background (still calling the model / GitHub and writing the trace).
        started = asyncio.Event()
        inner_cancelled = False

        async def body() -> None:
            nonlocal inner_cancelled
            started.set()
            try:
                await asyncio.sleep(3600)
            except asyncio.CancelledError:
                inner_cancelled = True
                raise

        outer = asyncio.create_task(run_with_time_budget(body, limit_s=1000))
        await started.wait()
        outer.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await outer

        self.assertTrue(inner_cancelled)


if __name__ == "__main__":
    unittest.main()
