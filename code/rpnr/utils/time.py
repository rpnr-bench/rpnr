from __future__ import annotations

from datetime import datetime, timezone


def utc_now_compact() -> str:
    """Return the current UTC time as ``YYYYMMDDTHHMMSSZ``.

    Used in trace and judgment filenames; the compact form keeps filenames
    sortable and shell-safe.
    """
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
