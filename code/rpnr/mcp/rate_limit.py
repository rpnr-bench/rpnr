from __future__ import annotations

import asyncio
import re
import time
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

from langchain_core.tools import StructuredTool


SEARCH_INTERVAL_S = 8.0
MAX_RETRIES = 3
RESET_BUFFER_S = 5
DEFAULT_RETRY_S = 65.0

_RATE_LIMIT_MARKERS = (
    "api rate limit exceeded",
    "secondary rate limit",
    "abuse detection",
    "too many requests",
)
_RESET_RE = re.compile(
    r"rate reset in\s*"
    r"(?:(\d+)\s*h)?\s*"
    r"(?:(\d+)\s*m)?\s*"
    r"(?:(\d+)\s*s)?",
    re.IGNORECASE,
)


def _is_github_rate_limit(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return any(marker in msg for marker in _RATE_LIMIT_MARKERS)


def _reset_delay_s(exc: BaseException) -> float:
    match = _RESET_RE.search(str(exc))
    if match is not None and any(match.groups()):
        hours, minutes, seconds = (int(value or 0) for value in match.groups())
        return hours * 3600 + minutes * 60 + seconds + RESET_BUFFER_S
    return DEFAULT_RETRY_S


def _is_bad_search_query(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return "422" in msg and (
        "unable to parse query" in msg
        or "validation failed" in msg
    )


class GitHubRateLimitGate:
    """Serialize code searches and retry the exact call after quota reset."""

    def __init__(
        self,
        *,
        interval: float = SEARCH_INTERVAL_S,
        retries: int = MAX_RETRIES,
        sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.interval = max(0.0, interval)
        self.retries = max(0, retries)
        self._sleep = sleep
        self._clock = clock
        self._lock = asyncio.Lock()
        self._last: float | None = None

    async def invoke(
        self,
        name: str,
        call: Callable[[], Awaitable[Any]],
    ) -> Any:
        if name == "search_code":
            async with self._lock:
                await self._pace()
                return await self._retry(name, call)
        return await self._retry(name, call)

    async def _pace(self) -> None:
        if self._last is not None:
            delay = self.interval - (self._clock() - self._last)
            if delay > 0:
                print(f"  GitHub search pacing: sleeping {delay:.1f}s")
                await self._sleep(delay)
        self._last = self._clock()

    async def _retry(
        self,
        name: str,
        call: Callable[[], Awaitable[Any]],
    ) -> Any:
        for attempt in range(self.retries + 1):
            try:
                return await call()
            except Exception as exc:
                if name == "search_code" and _is_bad_search_query(exc):
                    return (
                        "GitHub rejected this code-search query. "
                        "Use a shorter literal search term followed by qualifiers "
                        f"such as repo:, path:, or language:. Error: {exc}"
                    )
                if not _is_github_rate_limit(exc) or attempt >= self.retries:
                    raise

                delay = _reset_delay_s(exc)
                print(
                    f"  GitHub rate limit in {name}; sleeping {delay:.0f}s "
                    f"before retry {attempt + 1}/{self.retries}"
                )
                await self._sleep(delay)
                if name == "search_code":
                    self._last = self._clock()

        raise AssertionError("unreachable")


def wrap_github_tools(tools: Sequence[Any]) -> list[Any]:
    """Preserve MCP tool schemas while adding shared GitHub throttling."""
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


__all__ = ["GitHubRateLimitGate", "wrap_github_tools"]
