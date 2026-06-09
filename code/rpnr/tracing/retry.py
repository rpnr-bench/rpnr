"""Classify ``run_batch`` failures into transient vs permanent.

Used by the retry loop in ``notebooks/dev/batch_run_and_judge_free_models.ipynb``
(and any future shell script). The two retriable failure modes we
care about are:

1. **GitHub rate limit / abuse detection** — surfaces in
   ``run_batch`` as a ``ToolException`` or ``McpError`` whose
   ``exc_msg`` contains phrases like ``API rate limit exceeded``,
   ``429``, ``secondary rate limit``, etc.
2. **Timeout** — ``status: "timeout"`` written when the agent run
   exceeded ``task_timeout_s`` for that task.

Everything else (404 Not Found, malformed search queries, missing
files, ``BadRequest`` …) is treated as a permanent failure and is
left alone — re-running won't help and would mask real dataset
issues.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
import urllib.request
from pathlib import Path

from rpnr.tracing.layout import (
    FAILED_SUFFIX,
    FAILURES_SUBDIR,
    TRACES_SUBDIR,
    parse_trace_name,
)


# GitHub's REST API rate-limit signatures (primary 5000/h + secondary
# abuse detection on /search/code). ``429`` and ``too many requests``
# stay in the GitHub bucket as a fallback — OpenCode-shape 429s carry
# an additional ``FreeUsageLimitError`` / ``RateLimitError`` marker and
# are matched earlier in ``classify_failure_reason``.
_GITHUB_RL_PHRASES = (
    "api rate limit exceeded",
    "secondary rate limit",
    "abuse detection",
    "429",
    "too many requests",
)
# OpenCode (and any openai-client-shaped backend) rate-limit signatures.
# We deliberately key off the openai client's RateLimitError + the
# FreeUsageLimitError payload OpenCode returns on free tier.
_OPENCODE_RL_PHRASES = (
    "freeusagelimiterror",
    "ratelimiterror",
    "rate limit exceeded. please try again later",
)
# HTTP 5xx responses are transient by convention.
_TRANSIENT_5XX_RE = re.compile(r"\b5(00|02|03|04)\b")


FailureReason = str
"""One of: ``github_rate_limit`` | ``openai_rate_limit`` |
``timeout`` | ``github_5xx`` | ``permanent``."""

# The reasons that count as retriable. ``permanent`` is the only one
# we drop on the floor.
TRANSIENT_REASONS: tuple[FailureReason, ...] = (
    "github_rate_limit",
    "openai_rate_limit",
    "timeout",
    "github_5xx",
)


def classify_failure_reason(payload: dict) -> FailureReason:
    """Return a fine-grained category for one ``.failed.json`` payload.

    ``permanent`` covers everything that won't be helped by a retry
    (404 / 422 / "missing required parameter" / "path does not exist"
    / agent bugs / data bugs).
    """
    status = payload.get("status")
    if status == "timeout":
        return "timeout"
    if status != "fail":
        return "permanent"

    exc_type = (payload.get("exc_type") or "").lower()
    exc_msg = (payload.get("exc_msg") or "").lower()
    tb = (payload.get("traceback") or "").lower()
    haystack = f"{exc_type} {exc_msg} {tb}"

    # OpenCode / openai-client side first — its RateLimitError class
    # name is the strongest signal we have.
    if "ratelimiterror" in exc_type:
        return "openai_rate_limit"
    if "apiconnectionerror" in exc_type:
        return "openai_rate_limit"
    if any(phrase in haystack for phrase in _OPENCODE_RL_PHRASES):
        return "openai_rate_limit"

    # GitHub side next — primary, secondary, abuse all map to the
    # same /rate_limit bucket from our point of view.
    if any(phrase in haystack for phrase in _GITHUB_RL_PHRASES):
        return "github_rate_limit"

    # 5xx responses are usually retriable.
    if _TRANSIENT_5XX_RE.search(haystack):
        return "github_5xx"

    # Everything else (404, 422, missing arg, file-not-found, agent
    # bugs) is permanent — retrying won't change the outcome.
    return "permanent"


def is_transient_failure(payload: dict) -> bool:
    """Return True iff the failure is in one of the retriable buckets."""
    return classify_failure_reason(payload) in TRANSIENT_REASONS


def find_retriable_failures(
    run_dir: Path | str,
    *,
    reasons: tuple[FailureReason, ...] | None = None,
) -> list[str]:
    """Return task_ids whose **latest attempt** is a retriable failure.

    By default returns every failure in ``TRANSIENT_REASONS``
    (timeout / github_rate_limit / openai_rate_limit / github_5xx).
    Pass ``reasons=("github_rate_limit",)`` (or any subset) to retry
    only one category — handy when one bucket needs a different
    cooldown strategy than another (e.g. wait for OpenCode's daily
    reset but skip GitHub-RL tasks since those are already empty).

    A "task is done successfully" iff its latest attempt produced a
    trace **without** a sibling ``.failed.json``. A partial trace +
    failure sidecar sharing the same timestamp is one *failed* attempt
    — that's what happens when the agent crashes part-way (rate limit,
    timeout) and emits some tool-call output before the exception.

    Attempt-aware semantics: artefacts are grouped by their
    timestamp segment (the ``<TS>`` in ``<CFG>__<TID>__<TS>``). The
    highest timestamp per task is "the latest attempt"; we look at
    that attempt only, so retried tasks that eventually succeeded
    stop showing up here.
    """
    run_dir = Path(run_dir)
    allowed = set(reasons) if reasons is not None else set(TRANSIENT_REASONS)
    retriable: list[str] = []
    for task_id, payload in _latest_failure_per_task(run_dir).items():
        if classify_failure_reason(payload) in allowed:
            retriable.append(task_id)
    return sorted(retriable)


def classify_failures(
    run_dir: Path | str,
    *,
    task_universe: list[str] | None = None,
) -> dict[str, list[str]]:
    """Bucket every task's **latest attempt** by failure reason.

    Returns a dict keyed by every possible reason (``timeout``,
    ``github_rate_limit``, ``openai_rate_limit``, ``github_5xx``,
    ``permanent``) plus convenience aggregates ``transient`` (union
    of the retriable reasons) and ``permanent`` (single bucket).

    Uses the same attempt-aware semantics as
    ``find_retriable_failures`` — a task whose latest attempt produced
    a clean trace (no sibling ``.failed.json``) is considered
    successful and is excluded.

    Optional ``task_universe``: the full list of task_ids the caller
    expects to see (e.g. ``[t.id for t in tasks]``). When provided,
    an ``untouched`` bucket is populated with task_ids that have
    **no artefact at all** on disk — either never attempted, or
    force-removed by a retry that hasn't finished yet (i.e. the 10/20
    "in limbo" tasks that ``classify_failures`` previously missed).
    Without ``task_universe`` the ``untouched`` bucket stays empty.
    """
    run_dir = Path(run_dir)
    out: dict[str, list[str]] = {
        "github_rate_limit": [],
        "openai_rate_limit": [],
        "timeout": [],
        "github_5xx": [],
        "permanent": [],
        "transient": [],     # union of the 4 retriable reasons
        "untouched": [],     # populated only when task_universe is given
    }
    latest = _latest_failure_per_task(run_dir)
    for task_id, payload in latest.items():
        reason = classify_failure_reason(payload)
        out[reason].append(task_id)
        if reason in TRANSIENT_REASONS:
            out["transient"].append(task_id)

    if task_universe is not None:
        touched = _touched_task_ids(run_dir)
        out["untouched"] = sorted(set(task_universe) - touched)

    for key in out:
        out[key].sort()
    return out


def _touched_task_ids(run_dir: Path) -> set[str]:
    """Every task_id that has any artefact (trace or failure) under ``run_dir``."""
    touched: set[str] = set()
    traces_dir = run_dir / TRACES_SUBDIR
    failures_dir = run_dir / FAILURES_SUBDIR
    if traces_dir.is_dir():
        for tp in traces_dir.glob("*.jsonl"):
            parsed = parse_trace_name(tp)
            if parsed is not None:
                touched.add(parsed[1])
    if failures_dir.is_dir():
        for fp in failures_dir.glob(f"*{FAILED_SUFFIX}"):
            stem = fp.name[: -len(FAILED_SUFFIX)]
            parts = stem.split("__")
            if len(parts) == 3:
                touched.add(parts[1])
    return touched


def classify_failure_history(run_dir: Path | str) -> dict[str, list[tuple[str, str]]]:
    """Bucket EVERY ``.failed.json`` under ``run_dir`` by reason, including
    historical ones overwritten by later retries.

    Unlike ``classify_failures`` (which reports the latest attempt per
    task), this walks every failure sidecar on disk. Use to answer
    "across all my retry passes, how many times did I hit each kind
    of error?" — useful when retries themselves keep failing in new
    ways and you want to see the full picture, not just the current
    state.

    Returns ``{reason: [(task_id, timestamp), ...]}``. Each
    ``(task_id, ts)`` pair appears at most once per reason — if a
    task failed three times all with rate-limit, you see three
    entries; if it failed twice with rate-limit and once with 422,
    you see two rate-limit entries and one 422 entry.
    """
    run_dir = Path(run_dir)
    failures_dir = run_dir / FAILURES_SUBDIR
    out: dict[str, list[tuple[str, str]]] = {
        "github_rate_limit": [],
        "openai_rate_limit": [],
        "timeout": [],
        "github_5xx": [],
        "permanent": [],
    }
    if not failures_dir.is_dir():
        return out
    for fp in sorted(failures_dir.glob(f"*{FAILED_SUFFIX}")):
        stem = fp.name[: -len(FAILED_SUFFIX)]
        parts = stem.split("__")
        if len(parts) != 3:
            continue
        _config_name, task_id, ts = parts
        try:
            payload = json.loads(fp.read_text())
        except Exception:
            continue
        reason = classify_failure_reason(payload)
        out[reason].append((task_id, ts))
    return out


def summarize_failure_history(run_dir: Path | str) -> str:
    """Like ``summarize_failures`` but cumulative across all attempts.

    Counts every ``.failed.json`` ever written, not just the latest
    per task. Useful after multiple retry passes when ``summarize_failures``
    starts hiding the original failure mode because retries overwrote
    the latest-attempt classification.
    """
    history = classify_failure_history(run_dir)
    lines = ["failure history (cumulative across all attempts on disk):"]
    pretty = (
        ("github_rate_limit", "wait for GitHub quota"),
        ("openai_rate_limit", "wait for OpenCode reset / switch model"),
        ("timeout", "agent ran past task_timeout_s"),
        ("github_5xx", "GitHub upstream hiccup"),
        ("permanent", "dataset / agent bug — retry won't help"),
    )
    total = 0
    for reason, advice in pretty:
        entries = history.get(reason, [])
        if entries:
            distinct = len({tid for tid, _ts in entries})
            lines.append(
                f"  {reason:18s} {len(entries):>5d} attempts "
                f"({distinct} distinct tasks)    {advice}"
            )
            total += len(entries)
    lines.append(f"  ─── total failed attempts on disk: {total}")
    return "\n".join(lines)


def summarize_failures(
    run_dir: Path | str,
    *,
    task_universe: list[str] | None = None,
) -> str:
    """One-glance text summary of failure reasons with retry advice.

    Useful as the cell-after-run_batch output so you know whether
    to:

    - wait for GitHub's hourly quota (``github_rate_limit`` dominant);
    - wait for OpenCode's free-tier daily reset (``openai_rate_limit``);
    - leave it alone (``permanent`` — dataset / agent bug);
    - re-run untouched / force-removed tasks (``untouched``).

    Pass ``task_universe=[t.id for t in tasks]`` to surface
    "untouched" tasks (no artefact on disk — never attempted, or
    force-removed by an interrupted retry). Without it, untouched
    tasks stay invisible.
    """
    buckets = classify_failures(run_dir, task_universe=task_universe)
    lines = ["failure breakdown (by reason of latest attempt):"]
    pretty = (
        ("github_rate_limit", "wait for GitHub quota (hourly, < 1h)"),
        ("openai_rate_limit", "wait for OpenCode reset (free tier ~ daily)"),
        ("timeout", "retry — agent ran past task_timeout_s"),
        ("github_5xx", "retry — GitHub upstream hiccup"),
        ("permanent", "leave alone — dataset / agent bug, retry won't help"),
        ("untouched", "no artefact on disk — re-run with continue_run + force=False"),
    )
    for reason, advice in pretty:
        ids = buckets.get(reason, [])
        if ids:
            lines.append(f"  {reason:18s} {len(ids):>4d}    {advice}")
    if buckets["transient"]:
        lines.append(f"  ─── total transient (retriable): {len(buckets['transient'])}")
    return "\n".join(lines)


def _latest_failure_per_task(run_dir: Path) -> dict[str, dict]:
    """Return ``{task_id: failure_payload}`` for every task whose latest
    attempt is a failure (parses the ``.failed.json`` once).

    Internal helper shared by ``find_retriable_failures`` and
    ``classify_failures``; keeps the attempt-aware logic in one place.
    """
    traces_dir = run_dir / TRACES_SUBDIR
    failures_dir = run_dir / FAILURES_SUBDIR
    attempts: dict[str, dict[str, dict[str, Path]]] = {}

    if traces_dir.is_dir():
        for tp in traces_dir.glob("*.jsonl"):
            parsed = parse_trace_name(tp)
            if parsed is None:
                continue
            _config_name, task_id, ts = parsed
            attempts.setdefault(task_id, {}).setdefault(ts, {})["trace"] = tp

    if failures_dir.is_dir():
        for fp in failures_dir.glob(f"*{FAILED_SUFFIX}"):
            stem = fp.name[: -len(FAILED_SUFFIX)]
            parts = stem.split("__")
            if len(parts) != 3:
                continue
            _config_name, task_id, ts = parts
            attempts.setdefault(task_id, {}).setdefault(ts, {})["failure"] = fp

    out: dict[str, dict] = {}
    for task_id, by_ts in attempts.items():
        latest_ts = max(by_ts.keys())
        failure_path = by_ts[latest_ts].get("failure")
        if failure_path is None:
            continue
        try:
            out[task_id] = json.loads(failure_path.read_text())
        except Exception:
            out[task_id] = {}
    return out


# ---------------------------------------------------------------------
# GitHub rate-limit polling
# ---------------------------------------------------------------------


def get_github_rate_limit(token: str | None = None) -> dict:
    """Return the current state of the GitHub REST API rate limits for
    ``token`` (or ``GITHUB_PERSONAL_ACCESS_TOKEN`` from the env).

    Returns the raw payload from ``GET /rate_limit``; the buckets we
    care about for ``run_batch`` retries are::

        out["resources"]["core"]    # 5000/hour for authenticated users
        out["resources"]["search"]  # 30/min on /search/code
    """
    token = token or os.environ.get("GITHUB_PERSONAL_ACCESS_TOKEN")
    if not token:
        raise RuntimeError(
            "no GitHub token — pass token= or set GITHUB_PERSONAL_ACCESS_TOKEN"
        )
    req = urllib.request.Request(
        "https://api.github.com/rate_limit",
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "User-Agent": "rpnr-rate-limit-check",
        },
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.loads(resp.read())


async def wait_for_github_rate_limit(
    *,
    token: str | None = None,
    core_min: int = 200,
    search_min: int = 5,
    max_wait_s: int = 3700,
    poll_interval_s: int = 60,
) -> dict:
    """Sleep until GitHub's rate-limit quotas recover above thresholds.

    Polls ``/rate_limit`` and computes the next wake time from the
    ``reset`` epoch on whichever bucket is currently below threshold
    (with a 5 s safety buffer). Returns the final rate-limit payload
    once both ``core >= core_min`` and ``search >= search_min``.

    Defaults are tuned for ``run_batch`` retries: 200 remaining core
    requests is enough for ~10 tasks worth of MCP calls, and we want
    at least a few search-code requests left.

    Raises ``TimeoutError`` if recovery takes longer than ``max_wait_s``
    (default just over one hour, the natural ceiling on the core
    bucket).
    """
    start = time.monotonic()
    while True:
        try:
            data = get_github_rate_limit(token)
        except Exception as exc:
            print(f"  rate_limit query failed: {exc}; retry in {poll_interval_s}s")
            await asyncio.sleep(poll_interval_s)
            if time.monotonic() - start >= max_wait_s:
                raise TimeoutError("rate-limit recovery exceeded max_wait_s") from exc
            continue

        core = data["resources"]["core"]
        search = data["resources"]["search"]
        now = int(time.time())
        core_in = max(0, core["reset"] - now)
        search_in = max(0, search["reset"] - now)
        print(
            f"  core   remaining={core['remaining']:>5}/{core['limit']}, "
            f"reset in {core_in:>5}s    "
            f"search remaining={search['remaining']:>3}/{search['limit']}, "
            f"reset in {search_in:>3}s"
        )

        if core["remaining"] >= core_min and search["remaining"] >= search_min:
            return data

        # Wake when whichever blocking bucket resets, plus 5 s.
        wait = 5
        if core["remaining"] < core_min:
            wait = max(wait, core_in + 5)
        if search["remaining"] < search_min:
            wait = max(wait, search_in + 5)
        # Hold the cap so we re-poll periodically even if the API is
        # giving us bogus reset times.
        wait = min(wait, 600)

        elapsed = time.monotonic() - start
        remaining = max_wait_s - elapsed
        if remaining <= 0:
            raise TimeoutError(
                f"rate-limit recovery exceeded max_wait_s={max_wait_s}; "
                f"last state core={core['remaining']}, search={search['remaining']}"
            )
        wait = min(wait, int(remaining))
        if wait <= 0:
            await asyncio.sleep(1)
            continue
        print(f"  sleeping {wait}s …")
        await asyncio.sleep(wait)


__all__ = [
    "FailureReason",
    "TRANSIENT_REASONS",
    "classify_failure_history",
    "classify_failure_reason",
    "classify_failures",
    "find_retriable_failures",
    "get_github_rate_limit",
    "is_transient_failure",
    "summarize_failure_history",
    "summarize_failures",
    "wait_for_github_rate_limit",
]
