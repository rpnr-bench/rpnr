from __future__ import annotations

import asyncio
import contextvars
import json
import re
import time
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

from langchain_core.tools import StructuredTool


# ---------------------------------------------------------------------
# Official GitHub rate limits (REST API, verified against docs 2026-06)
# https://docs.github.com/en/rest/using-the-rest-api/rate-limits-for-the-rest-api
# https://docs.github.com/en/rest/search/search
#
# Primary (per hour): unauth 60; PAT 5,000; OAuth 5,000 (15k Enterprise
#   Cloud); GitHub App install 5,000-12,500 (15k EC); GITHUB_TOKEN
#   1,000/repo. None of these bind us — an 8-wide read-only agent run
#   stays far under 5,000/hour.
#
# Search (custom, per minute, authenticated):
#   - general search endpoints (issues/repos/commits/...): 30/min
#   - the Search code endpoint (`search_code`):             10/min  <-- binds us
#   - any unauthenticated search:                           10/min
#
# Secondary (account-wide, across ALL endpoints): <=100 concurrent;
#   <=900 points/min REST (GET/HEAD/OPTIONS=1pt, mutating=5pt); <=80
#   content-creating/min & 500/hour (read-only token never trips these);
#   <=90s CPU per 60s real. On breach GitHub returns `Retry-After`
#   and/or `x-ratelimit-reset`; the MCP server surfaces these in the
#   error text as "[rate reset in 2m42s]" (primary) or "[retry after
#   30s]" (secondary/abuse).
#
# Design consequences:
#   * Code search at 10/min is a hard ceiling — concurrency can't beat it.
#     We pace ONLY `search_code` and let every other tool run fully
#     parallel (file reads etc. are nowhere near any limit at 8-wide).
#   * Identical searches share one in-flight request and one cached result.
#     This matters because weaker models often repeat a zero-result query.
#   * Pacing reserves time slots WITHOUT holding a lock across the
#     network call or the cooldown sleep, so one stalled search never
#     freezes the other concurrent agents.
#   * On a rate-limit error we honour the REAL cooldown parsed from the
#     message (reset / retry-after), shared across all tasks, instead of
#     blindly sleeping a fixed amount.
# ---------------------------------------------------------------------

# Code-search ceiling with a 10% safety margin (9/min, 6.7s between
# searches). Tunable via the gate constructor.
CODE_SEARCH_PER_MIN = 10.0
CODE_SEARCH_SAFETY = 0.9
MAX_RETRIES = 3
RESET_BUFFER_S = 5.0
# Last-resort wait only when GitHub gave us no parseable cooldown. Kept
# conservative so we don't immediately re-trip and burn a retry.
FALLBACK_COOLDOWN_S = 60.0

_RATE_LIMIT_MARKERS = (
    "api rate limit exceeded",
    "secondary rate limit",
    "abuse detection",
    "too many requests",
)

# go-github surfaces the real cooldown as a Go duration after one of two
# phrases: "[rate reset in 2m42s]" (primary) or "[retry after 30s]"
# (secondary). Some paths instead echo a bare "Retry-After: 45" header.
_DURATION_PHRASE_RE = re.compile(
    r"(?:rate reset in|retry[\s-]*after)\s*"
    r"(?:(\d+)\s*h)?\s*(?:(\d+)\s*m)?\s*(?:(\d+)\s*s)?",
    re.IGNORECASE,
)
_RETRY_AFTER_SECONDS_RE = re.compile(
    r"retry[\s-]*after\s*[:=]\s*(\d+)",
    re.IGNORECASE,
)


class TimeBudget:
    """A wall-clock budget that can be *paused* while a task is parked on a
    shared GitHub rate-limit cooldown.

    A task's timeout is meant to bound how long the *agent* works, not how long
    GitHub makes us wait. When a rate limit trips, every caller sleeps out the
    real reset window (potentially minutes, and for the primary 5k/hour limit
    up to an hour). Counting that sleep against the task timeout would make
    rate-limited tasks spuriously time out. So the gate pauses this budget for
    the duration of each cooldown sleep, and the run-level watchdog measures
    ``elapsed()`` (which excludes paused time) instead of raw wall clock.

    Pause/resume are reference-counted so nested or overlapping cooldown waits
    behave correctly.
    """

    def __init__(self, limit_s: float, *, clock: Callable[[], float] = time.monotonic) -> None:
        self.limit_s = limit_s
        self._clock = clock
        self._start = clock()
        self._frozen = 0.0
        self._paused_at: float | None = None
        self._depth = 0

    def pause(self) -> None:
        self._depth += 1
        if self._paused_at is None:
            self._paused_at = self._clock()

    def resume(self) -> None:
        if self._depth == 0:
            return
        self._depth -= 1
        if self._depth == 0 and self._paused_at is not None:
            self._frozen += self._clock() - self._paused_at
            self._paused_at = None

    @property
    def paused(self) -> bool:
        return self._paused_at is not None

    def elapsed(self) -> float:
        frozen = self._frozen
        if self._paused_at is not None:
            frozen += self._clock() - self._paused_at
        return (self._clock() - self._start) - frozen

    def remaining(self) -> float:
        return self.limit_s - self.elapsed()


# The budget for the currently running task. Set by the run-level watchdog and
# read by the gate so cooldown sleeps can be excluded from the task timeout.
# Carried in a contextvar so each concurrent task sees its own budget, and so
# the same budget object is shared with any sub-task the gate spawns (e.g. the
# deduplicated ``search_code`` request).
active_budget: contextvars.ContextVar[TimeBudget | None] = contextvars.ContextVar(
    "rpnr_active_budget", default=None
)


class _CooldownGroup:
    """Budgets of dedup waiters that should be paused exactly when the shared
    ``search_code`` task they are waiting on is parked on a cooldown.

    A waiter runs in its own context, so the shared task's ``_await_cooldown``
    cannot pause it directly. Instead the shared task pauses/resumes this group
    around each cooldown sleep, and waiters join/leave it for the duration of
    their wait. Crucially we pause *only* the cooldown window — a waiter parked
    on an ordinary slow (or hung) shared request keeps accruing time and can
    still time out. Joining mid-cooldown pauses immediately so there is no gap.
    """

    def __init__(self) -> None:
        self._members: set[TimeBudget] = set()
        self._paused = False

    def add(self, budget: TimeBudget) -> None:
        self._members.add(budget)
        if self._paused:
            budget.pause()

    def remove(self, budget: TimeBudget) -> None:
        if budget not in self._members:
            return
        self._members.discard(budget)
        if self._paused:
            budget.resume()

    def pause_all(self) -> None:
        if self._paused:
            return
        self._paused = True
        for budget in self._members:
            budget.pause()

    def resume_all(self) -> None:
        if not self._paused:
            return
        self._paused = False
        for budget in list(self._members):
            budget.resume()


def _is_github_rate_limit(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return any(marker in msg for marker in _RATE_LIMIT_MARKERS)


def _cooldown_delay_s(exc: BaseException) -> float:
    """Real cooldown (seconds) parsed from the error, else the fallback.

    Handles the three formats the GitHub MCP server can surface:
      * "[rate reset in 1h2m3s]"   -> primary reset
      * "[retry after 30s]"        -> secondary / abuse
      * "Retry-After: 45"          -> echoed HTTP header
    """
    text = str(exc)

    header = _RETRY_AFTER_SECONDS_RE.search(text)
    if header is not None:
        return int(header.group(1)) + RESET_BUFFER_S

    match = _DURATION_PHRASE_RE.search(text)
    if match is not None and any(match.groups()):
        hours, minutes, seconds = (int(value or 0) for value in match.groups())
        total = hours * 3600 + minutes * 60 + seconds
        if total > 0:
            return total + RESET_BUFFER_S

    return FALLBACK_COOLDOWN_S


def _is_bad_search_query(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return "422" in msg and (
        "unable to parse query" in msg
        or "validation failed" in msg
    )


class _SlotPacer:
    """Reserve evenly spaced time slots without holding a lock across the
    wait, so concurrent callers are paced to ``per_minute`` but never
    block each other's in-flight work.

    A short mutex guards only the slot arithmetic; the actual sleep
    happens after it is released. Idle time is banked up to ``burst``
    slots so a quiet period can be followed by a small burst.
    """

    def __init__(
        self,
        *,
        per_minute: float,
        burst: float,
        clock: Callable[[], float],
        sleep: Callable[[float], Awaitable[Any]],
    ) -> None:
        self._interval = 60.0 / per_minute if per_minute > 0 else 0.0
        self._burst = max(0.0, burst)
        self._clock = clock
        self._sleep = sleep
        self._lock = asyncio.Lock()
        self._next_slot: float | None = None

    async def acquire(self) -> None:
        if self._interval <= 0:
            return
        async with self._lock:
            now = self._clock()
            floor = now - self._burst * self._interval
            start = max(self._next_slot if self._next_slot is not None else now, floor)
            self._next_slot = start + self._interval
            wait = start - now
        if wait > 0:
            await self._sleep(wait)


class GitHubRateLimitGate:
    """Pace code searches to GitHub's real ceiling and back off the exact
    cooldown GitHub reports, shared across all concurrent callers.

    Only ``search_code`` is paced (it is the binding 10/min limit); every
    other tool runs unthrottled but still respects a shared cooldown
    window and retries rate-limit errors with the real reset time.
    """

    def __init__(
        self,
        *,
        code_search_per_min: float = CODE_SEARCH_PER_MIN * CODE_SEARCH_SAFETY,
        burst: float = 1.0,
        retries: int = MAX_RETRIES,
        sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.retries = max(0, retries)
        self._sleep = sleep
        self._clock = clock
        self._pacer = _SlotPacer(
            per_minute=max(0.0, code_search_per_min),
            burst=burst,
            clock=clock,
            sleep=sleep,
        )
        # Shared cooldown deadline (monotonic). Armed from a parsed reset
        # time when any call trips a rate limit; honoured by every caller
        # before its next attempt so the whole run backs off together.
        self._cooldown_until: float = 0.0
        self._cache: dict[str, Any] = {}
        self._inflight: dict[str, asyncio.Task[Any]] = {}
        # Per in-flight search: budgets of dedup waiters to pause during the
        # shared task's cooldown sleeps. Keyed like ``_inflight``.
        self._cooldown_groups: dict[str, _CooldownGroup] = {}
        self._cache_lock = asyncio.Lock()

    async def invoke(
        self,
        name: str,
        call: Callable[[], Awaitable[Any]],
        *,
        cache_key: str | None = None,
    ) -> Any:
        if name == "search_code" and cache_key is not None:
            return await self._cached_invoke(name, cache_key, call)
        return await self._invoke(name, call)

    async def _cached_invoke(
        self,
        name: str,
        key: str,
        call: Callable[[], Awaitable[Any]],
    ) -> Any:
        async with self._cache_lock:
            if key in self._cache:
                return self._cache[key]
            task = self._inflight.get(key)
            created = task is None
            if created:
                group = self._cooldown_groups[key] = _CooldownGroup()
                task = asyncio.create_task(self._invoke(name, call, group=group))
                self._inflight[key] = task
            else:
                group = self._cooldown_groups.get(key)

        # The shared task runs in the *creator's* context, so it can't pause a
        # dedup waiter's budget directly. A waiter joins the shared task's
        # cooldown group so its budget is paused for exactly the cooldown
        # sleeps — not for an ordinary slow or hung shared request, which must
        # still count against the waiter's timeout.
        budget = None if created else active_budget.get()
        if budget is not None and group is not None:
            group.add(budget)
        try:
            result = await asyncio.shield(task)
        except BaseException:
            if task.done():
                async with self._cache_lock:
                    if self._inflight.get(key) is task:
                        self._inflight.pop(key, None)
                        self._cooldown_groups.pop(key, None)
            raise
        finally:
            if budget is not None and group is not None:
                group.remove(budget)

        async with self._cache_lock:
            self._cache[key] = result
            if self._inflight.get(key) is task:
                self._inflight.pop(key, None)
                self._cooldown_groups.pop(key, None)
        return result

    async def _invoke(
        self,
        name: str,
        call: Callable[[], Awaitable[Any]],
        *,
        group: _CooldownGroup | None = None,
    ) -> Any:
        is_search = name == "search_code"
        for attempt in range(self.retries + 1):
            await self._await_cooldown(group)
            if is_search:
                await self._pacer.acquire()
            try:
                return await call()
            except Exception as exc:
                if is_search and _is_bad_search_query(exc):
                    return (
                        "GitHub rejected this code-search query. "
                        "Use a shorter literal search term followed by qualifiers "
                        f"such as repo:, path:, or language:. Error: {exc}"
                    )
                if not _is_github_rate_limit(exc) or attempt >= self.retries:
                    raise

                delay = _cooldown_delay_s(exc)
                self._arm_cooldown(delay)
                print(
                    f"  GitHub rate limit in {name}; cooling down {delay:.0f}s "
                    f"(real reset) before retry {attempt + 1}/{self.retries}"
                )
                # No sleep here: the next loop iteration waits on the
                # shared cooldown, so concurrent callers back off together
                # and none holds a lock while waiting.

        raise AssertionError("unreachable")

    def _arm_cooldown(self, delay_s: float) -> None:
        self._cooldown_until = max(self._cooldown_until, self._clock() + delay_s)

    async def _await_cooldown(self, group: _CooldownGroup | None = None) -> None:
        while True:
            delay = self._cooldown_until - self._clock()
            if delay <= 0:
                return
            # Don't let the rate-limit backoff burn the task's timeout: pause
            # the active budget (this caller) and any dedup waiters parked on
            # this shared search for exactly as long as we sleep here.
            budget = active_budget.get()
            if budget is not None:
                budget.pause()
            if group is not None:
                group.pause_all()
            try:
                await self._sleep(delay)
            finally:
                if group is not None:
                    group.resume_all()
                if budget is not None:
                    budget.resume()


def wrap_github_tools(tools: Sequence[Any]) -> list[Any]:
    """Preserve MCP tool schemas while adding shared GitHub throttling.

    NOTE: the gate is per-process. Running several ``run_batch``
    processes against the same account each get an independent gate and
    can collectively exceed the 10/min code-search ceiling — cross-process
    coordination (file lock / shared store) would be needed for that.
    Within one process, any concurrency is correctly paced.
    """
    gate = GitHubRateLimitGate()
    out: list[Any] = []

    for tool in tools:
        async def invoke_tool(
            _tool: Any = tool,
            **kwargs: Any,
        ) -> Any:
            result = await gate.invoke(
                _tool.name,
                lambda: _tool.ainvoke(kwargs),
                cache_key=(
                    json.dumps(kwargs, sort_keys=True, default=str)
                    if _tool.name == "search_code"
                    else None
                ),
            )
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


async def run_with_time_budget(
    coro_factory: Callable[[], Awaitable[Any]],
    *,
    limit_s: float,
    clock: Callable[[], float] = time.monotonic,
    poll_s: float = 1.0,
) -> Any:
    """Run ``coro_factory()`` under a timeout that excludes GitHub cooldowns.

    Drop-in replacement for ``asyncio.wait_for(coro, timeout=limit_s)`` that
    measures a :class:`TimeBudget` instead of raw wall clock. While the gate
    has the budget paused (parked on a rate-limit cooldown), the timeout does
    not advance. Raises ``asyncio.TimeoutError`` when the *active* time exceeds
    ``limit_s``, matching ``wait_for`` so callers' ``except`` clauses are
    unchanged.

    The budget is published via the ``active_budget`` contextvar before the
    task is spawned, so the spawned task (and any sub-tasks the gate creates)
    inherit it.
    """
    budget = TimeBudget(limit_s, clock=clock)
    token = active_budget.set(budget)
    task: asyncio.Task[Any] | None = None
    try:
        task = asyncio.create_task(coro_factory())
        while True:
            remaining = budget.remaining()
            if remaining <= 0 and not budget.paused:
                raise asyncio.TimeoutError
            # When paused, ``remaining`` is frozen; poll until it resumes.
            wait = poll_s if budget.paused else max(remaining, 0.0)
            done, _ = await asyncio.wait({task}, timeout=max(wait, 0.05))
            if done:
                return task.result()
    finally:
        # Covers both the timeout above and an outer cancellation of this
        # watchdog: never leave the agent task running in the background still
        # calling the model / GitHub and writing the trace.
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
        active_budget.reset(token)


__all__ = [
    "GitHubRateLimitGate",
    "TimeBudget",
    "active_budget",
    "run_with_time_budget",
    "wrap_github_tools",
]
