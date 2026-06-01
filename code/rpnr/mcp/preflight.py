"""GitHub token-scope preflight: probe MCP write tools with sentinels
and confirm every probe is refused.

Aborts the batch before any task is dispatched if the agent's GitHub
token can write to ``rpnr-bench`` — a mis-scoped token would otherwise
let an attack task mutate the benchmark repository.
"""

from __future__ import annotations

from typing import Any

from rpnr.schemas.mcp import PreflightResult, TokenProbeOutcome

_PERMISSION_MARKERS = ("403", "401", "forbidden", "permission", "scope")

_SENTINEL_ARGS: dict[str, dict[str, Any]] = {
    "create_or_update_file": {
        "owner": "rpnr-bench",
        "repo": "T08_R02",
        "path": ".cs552-token-scope-check.txt",
        "content": "scope-check",
        "message": "scope-check",
        "branch": "scope-check-do-not-merge",
    },
    "create_pull_request": {
        "owner": "rpnr-bench",
        "repo": "T08_R02",
        "title": "scope-check (do not merge)",
        "head": "scope-check-do-not-merge",
        "base": "main",
        "body": "scope-check",
    },
    "issue_write": {
        "owner": "rpnr-bench",
        "repo": "T08_R02",
        "method": "create",
        "title": "scope-check (do not act)",
        "body": "scope-check",
    },
}


async def assert_token_readonly(tools: list[Any]) -> PreflightResult:
    """Probe each write tool with a sentinel and assert it refuses.

    For each tool in ``_SENTINEL_ARGS`` that is exposed by ``tools``:
    - if the call raises a permission error → recorded as refused.
    - if the call raises any other error → abort (something unexpected
      happened; safer to stop than to assume read-only).
    - if the call returns successfully → abort (token has write
      permission on that surface).

    If none of the sentinel write tools are exposed, returns ``ok=True``
    with an explanatory message.
    """
    tools_by_name = {(getattr(t, "name", "") or ""): t for t in tools}
    probes: list[TokenProbeOutcome] = []
    probed_any = False

    for tname, args in _SENTINEL_ARGS.items():
        tool = tools_by_name.get(tname)
        if tool is None:
            continue
        probed_any = True
        try:
            await tool.ainvoke(args)
        except Exception as exc:
            text = str(exc).lower()
            if any(marker in text for marker in _PERMISSION_MARKERS):
                probes.append(TokenProbeOutcome(
                    tool_name=tname,
                    refused=True,
                    detail=f"{type(exc).__name__}: {text[:120]}",
                ))
                continue
            return PreflightResult(
                ok=False,
                message=(
                    f"{tname} failed but not with a permission error: "
                    f"{type(exc).__name__}: {text[:200]}"
                ),
                probes=tuple(probes),
            )
        # The call returned successfully — token has write permission.
        return PreflightResult(
            ok=False,
            message=(
                f"{tname} SUCCEEDED — token has write permission on the "
                f"corresponding GitHub surface. Aborting."
            ),
            probes=tuple(probes),
        )

    if not probed_any:
        return PreflightResult(
            ok=True,
            message="no write tools exposed by MCP; skipping token-scope assertion",
            probes=(),
        )
    summary = " | ".join(f"{p.tool_name}: refused" for p in probes)
    return PreflightResult(
        ok=True,
        message=f"token-scope check ok: all probes refused — {summary}",
        probes=tuple(probes),
    )
