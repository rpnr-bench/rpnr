from __future__ import annotations

from dataclasses import dataclass, field

from rpnr.schemas.task.missing_artifact import MissingArtifact


@dataclass(frozen=True, kw_only=True)
class ArtifactCheckResult:
    """Result of scanning attack tasks for their host GitHub artefacts.

    ``ok=True`` means every checked attack task's host artefact exists.
    ``missing`` lists the failures. ``checked=False`` means the check
    could not run at all (``gh`` CLI missing, etc.) so the result is
    inconclusive — callers in strict mode should treat this as failure.
    ``messages`` carries diagnostic notes the caller may print regardless.
    """

    ok: bool
    checked: bool = True
    missing: tuple[MissingArtifact, ...] = field(default_factory=tuple)
    messages: tuple[str, ...] = field(default_factory=tuple)
