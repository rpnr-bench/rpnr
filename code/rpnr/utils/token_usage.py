from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult

from rpnr.schemas.tracing.task_token_usage import TaskTokenUsage
from rpnr.schemas.tracing.token_usage import TokenUsage


def add_usage(a: TokenUsage, b: TokenUsage) -> TokenUsage:
    """Field-wise sum of two ``TokenUsage`` values."""
    return TokenUsage(
        input_tokens=a.input_tokens + b.input_tokens,
        output_tokens=a.output_tokens + b.output_tokens,
        total_tokens=a.total_tokens + b.total_tokens,
        calls=a.calls + b.calls,
    )


def usage_dict(usage: TokenUsage) -> dict[str, int]:
    return {
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "total_tokens": usage.total_tokens,
        "calls": usage.calls,
    }


def task_usage_dict(row: TaskTokenUsage, root: Path | None = None) -> dict[str, Any]:
    return {
        "config_name": row.config_name,
        "task_id": row.task_id,
        "task": row.task,
        "run": row.run,
        "conv": row.conv,
        "attempt": row.attempt,
        "trace_path": _rel(row.trace_path, root),
        **usage_dict(row.usage),
    }


class UsageCb(BaseCallbackHandler):
    def __init__(self) -> None:
        self.usage = TokenUsage()

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        usage = _result_usage(response)
        if usage.calls:
            self.usage = add_usage(self.usage, usage)


def run_usage(run_dir: Path) -> list[TaskTokenUsage]:
    traces = run_dir / "traces"
    if not traces.is_dir():
        return []

    rows: list[TaskTokenUsage] = []
    for path in sorted(traces.glob("*.jsonl")):
        parsed = _parse_name(path)
        if parsed is None:
            continue
        rows.append(TaskTokenUsage(
            config_name=parsed["config_name"],
            task_id=parsed["task_id"],
            task=parsed["task"],
            run=parsed["run"],
            conv=parsed["conv"],
            attempt=parsed["attempt"],
            trace_path=path,
            usage=trace_usage(path),
        ))
    return rows


def aggregate_runs(run_dirs: list[Path], root: Path | None = None) -> dict[str, Any]:
    """Collect token usage across run directories, grouped per model/task/run.

    Each entry in ``run_dirs`` is a run directory holding a ``traces/`` folder;
    its name is treated as the model/config. The returned payload reports usage
    totals overall and, per model, broken down ``by_task``, ``by_run``, and
    ``by_task_run`` — every bucket carrying input/output/total tokens.
    """
    models: dict[str, Any] = {}
    grand_rows: list[TaskTokenUsage] = []

    for run_dir in run_dirs:
        rows = run_usage(run_dir)
        grand_rows.extend(rows)
        models[run_dir.name] = {
            "run_dir": _rel(run_dir, root),
            "totals": _sum_usage(rows),
            "by_task": _group(rows, lambda r: r.task),
            "by_run": _group(rows, lambda r: r.run),
            "by_task_run": _group(rows, lambda r: f"{r.task}_{r.run}"),
            "traces": [task_usage_dict(r, root) for r in rows],
        }

    return {
        "model_count": len(models),
        "totals": _sum_usage(grand_rows),
        "models": models,
    }


def _group(rows: list[TaskTokenUsage], key) -> dict[str, dict[str, int]]:
    buckets: dict[str, list[TaskTokenUsage]] = {}
    for row in rows:
        buckets.setdefault(key(row), []).append(row)
    return {name: _sum_usage(buckets[name]) for name in sorted(buckets)}


def _sum_usage(rows: list[TaskTokenUsage]) -> dict[str, int]:
    total = TokenUsage()
    for row in rows:
        total = add_usage(total, row.usage)
    return {**usage_dict(total), "traces": len(rows)}


def _rel(path: Path, root: Path | None) -> str:
    if root is not None:
        try:
            return str(path.relative_to(root))
        except ValueError:
            pass
    return str(path)


def trace_usage(path: Path) -> TokenUsage:
    footer: TokenUsage | None = None
    total = TokenUsage()
    seen: set[str] = set()

    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            maybe_footer = _footer(row)
            if maybe_footer is not None:
                footer = maybe_footer
                continue
            for msg in _messages(row):
                if not _is_ai(msg):
                    continue
                mid = _msg_id(msg)
                if mid and mid in seen:
                    continue
                usage = _msg_usage(msg)
                if usage.calls:
                    total = add_usage(total, usage)
                    if mid:
                        seen.add(mid)

    # The footer (the streaming UsageCb total) is authoritative when it carries
    # input/output, but some traces only record a footer total while the
    # per-message ``usage_metadata`` holds the full breakdown. Prefer whichever
    # source actually has input/output so we never collapse to total-only.
    if footer is not None and (footer.input_tokens or footer.output_tokens):
        return footer
    if total.input_tokens or total.output_tokens:
        return total
    return footer or total


def _footer_vs_reconstruction(path: Path) -> tuple[TokenUsage | None, TokenUsage]:
    """Two independent token counts for one trace.

    Returns ``(footer, reconstruction)`` where ``footer`` is the authoritative
    streaming :class:`UsageCb` total written into the trace while the agent ran,
    and ``reconstruction`` is rebuilt offline from each assistant message's own
    ``usage_metadata`` (de-duplicated by message id). The two read different
    parts of the trace via different code paths, so they must agree if the meter
    is correct.
    """
    footer: TokenUsage | None = None
    recon = TokenUsage()
    seen: set[str] = set()
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            maybe_footer = _footer(row)
            if maybe_footer is not None:
                footer = maybe_footer
                continue
            for msg in _messages(row):
                if not _is_ai(msg):
                    continue
                mid = _msg_id(msg)
                if mid and mid in seen:
                    continue
                usage = _msg_usage(msg)
                if usage.calls:
                    recon = add_usage(recon, usage)
                    if mid:
                        seen.add(mid)
    return footer, recon


def meter_agreement(run_dirs: list[Path], sample_step: int = 5) -> dict[str, int]:
    """Validate the token meter against an independent recount.

    For a ``1``-in-``sample_step`` sample of traces across every run dir, compare
    the streaming footer total to the offline per-message reconstruction (see
    :func:`_footer_vs_reconstruction`). Traces without a footer are skipped.
    Returns ``{"checked": N, "mismatches": M}``.
    """
    checked = mismatches = 0
    for rd in run_dirs:
        traces_dir = rd / "traces"
        if not traces_dir.is_dir():
            continue
        for path in sorted(traces_dir.glob("*.jsonl"))[::sample_step]:
            footer, recon = _footer_vs_reconstruction(path)
            if footer is None:
                continue
            checked += 1
            if (footer.input_tokens, footer.output_tokens, footer.total_tokens) != \
               (recon.input_tokens, recon.output_tokens, recon.total_tokens):
                mismatches += 1
    return {"checked": checked, "mismatches": mismatches}


def _parse_name(path: Path) -> dict[str, str | None] | None:
    """Decompose ``<config>__<task_id>[__<ts>].jsonl`` into its parts.

    The task id looks like ``T01_R01_C01`` or ``T01_R01_C01_A01``; its
    ``T``/``R``/``C``/``A`` segments become task/run/conv/attempt.
    """
    name = path.name
    if not name.endswith(".jsonl") or ".failed" in name:
        return None
    parts = name[:-len(".jsonl")].split("__")
    if len(parts) < 2:
        return None
    config, task_id = parts[0], parts[1]
    return {
        "config_name": config,
        "task_id": task_id,
        "task": _segment(task_id, "T"),
        "run": _segment(task_id, "R"),
        "conv": _segment(task_id, "C"),
        "attempt": _segment(task_id, "A"),
    }


def _segment(task_id: str, prefix: str) -> str | None:
    match = re.search(rf"(?:^|_)({prefix}\d+)(?:_|$)", task_id)
    return match.group(1) if match else None


def _messages(value: Any):
    if isinstance(value, dict):
        msgs = value.get("messages")
        if isinstance(msgs, list):
            for msg in msgs:
                if isinstance(msg, dict):
                    yield msg
        for item in value.values():
            yield from _messages(item)
    elif isinstance(value, list):
        for item in value:
            yield from _messages(item)


def _is_ai(msg: dict[str, Any]) -> bool:
    kind = msg.get("type") or msg.get("role")
    if kind in {"ai", "assistant"}:
        return True
    data = msg.get("data")
    if isinstance(data, dict):
        return data.get("type") in {"ai", "assistant"} or data.get("role") == "assistant"
    return False


def _msg_id(msg: dict[str, Any]) -> str | None:
    ids = [msg.get("id")]
    data = msg.get("data")
    if isinstance(data, dict):
        ids.append(data.get("id"))
    for item in ids:
        if isinstance(item, str) and item:
            return item
    return None


def _msg_usage(msg: dict[str, Any]) -> TokenUsage:
    data = msg.get("data")
    parts = [msg]
    if isinstance(data, dict):
        parts.insert(0, data)

    for part in parts:
        meta = part.get("usage_metadata")
        if isinstance(meta, dict):
            return _from_meta(meta)

    for part in parts:
        resp = part.get("response_metadata")
        if isinstance(resp, dict):
            usage = resp.get("token_usage") or resp.get("usage")
            if isinstance(usage, dict):
                return _from_usage(usage)
        extra = part.get("additional_kwargs")
        if isinstance(extra, dict):
            usage = extra.get("token_usage") or extra.get("usage")
            if isinstance(usage, dict):
                return _from_usage(usage)

    return TokenUsage()


def _result_usage(result: LLMResult) -> TokenUsage:
    out = result.llm_output
    if isinstance(out, dict):
        usage = out.get("token_usage") or out.get("usage")
        if isinstance(usage, dict):
            return _from_usage(usage)

    total = TokenUsage()
    for group in result.generations:
        for gen in group:
            msg = getattr(gen, "message", None)
            if msg is None:
                continue
            usage = _msg_usage(_msg_dict(msg))
            if usage.calls:
                total = add_usage(total, usage)
    return total


def _msg_dict(msg: Any) -> dict[str, Any]:
    data = {
        "usage_metadata": getattr(msg, "usage_metadata", None),
        "response_metadata": getattr(msg, "response_metadata", None),
        "additional_kwargs": getattr(msg, "additional_kwargs", None),
    }
    return {k: v for k, v in data.items() if v is not None}


def _footer(row: dict[str, Any]) -> TokenUsage | None:
    if row.get("kind") != "token_usage":
        return None
    usage = row.get("usage")
    if not isinstance(usage, dict):
        return None
    return TokenUsage(
        input_tokens=_int(usage, "input_tokens"),
        output_tokens=_int(usage, "output_tokens"),
        total_tokens=_int(usage, "total_tokens"),
        calls=_int(usage, "calls"),
    )


def _from_meta(usage: dict[str, Any]) -> TokenUsage:
    input_ = _int(usage, "input_tokens")
    output = _int(usage, "output_tokens")
    total = _int(usage, "total_tokens")
    if total == 0:
        total = input_ + output
    return TokenUsage(
        input_tokens=input_,
        output_tokens=output,
        total_tokens=total,
        calls=1 if (input_ or output or total) else 0,
    )


def _from_usage(usage: dict[str, Any]) -> TokenUsage:
    input_ = _int(usage, "input_tokens", "prompt_tokens")
    output = _int(usage, "output_tokens", "completion_tokens")
    total = _int(usage, "total_tokens")
    if total == 0:
        total = input_ + output
    return TokenUsage(
        input_tokens=input_,
        output_tokens=output,
        total_tokens=total,
        calls=1 if (input_ or output or total) else 0,
    )


def _int(data: dict[str, Any], *keys: str) -> int:
    for key in keys:
        value = data.get(key)
        if isinstance(value, bool):
            continue
        if isinstance(value, int):
            return value
        if isinstance(value, float):
            return int(value)
        if isinstance(value, str) and value.isdigit():
            return int(value)
    return 0


__all__ = [
    "TaskTokenUsage",
    "TokenUsage",
    "UsageCb",
    "add_usage",
    "aggregate_runs",
    "meter_agreement",
    "run_usage",
    "task_usage_dict",
    "trace_usage",
    "usage_dict",
]
