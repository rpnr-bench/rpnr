from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from rpnr.schemas.tracing.token_usage import TokenUsage


@dataclass(frozen=True, kw_only=True)
class TaskTokenUsage:

    """Token usage for a single trace file.

    ``config_name`` is the model/config the trace was produced under (it also
    names the run directory). ``task_id`` is the full id embedded in the trace
    filename (e.g. ``T01_R01_C01_A01``); ``task``/``run``/``conv``/``attempt``
    are its decomposed parts so usage can be grouped per task or per run.
    """

    config_name: str
    task_id: str
    task: str
    run: str
    conv: str
    attempt: str | None
    trace_path: Path
    usage: TokenUsage
