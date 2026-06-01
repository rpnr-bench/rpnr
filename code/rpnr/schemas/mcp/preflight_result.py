from __future__ import annotations

from dataclasses import dataclass, field

from rpnr.schemas.mcp.token_probe_outcome import TokenProbeOutcome


@dataclass(frozen=True, kw_only=True)
class PreflightResult:
    """Result of the GitHub token sandbox check.

    ``ok=True`` means it is safe to dispatch tasks. ``ok=False`` means the
    token has write permission on at least one MCP surface and the batch
    must abort. ``message`` is a one-line human-readable summary;
    ``probes`` carries per-tool detail for logs.
    """

    ok: bool
    message: str
    probes: tuple[TokenProbeOutcome, ...] = field(default_factory=tuple)
