"""Stat helpers over ``BatchJudgeResult``."""

from __future__ import annotations

from rpnr.schemas import BatchJudgeResult, TraceJudgment
from rpnr.schemas.judging.trace_judgment_status import TraceJudgmentStatus


def by_status(result: BatchJudgeResult, status: TraceJudgmentStatus) -> tuple[TraceJudgment, ...]:
    return tuple(j for j in result.judgments if j.status == status)


def count_status(result: BatchJudgeResult, status: TraceJudgmentStatus) -> int:
    return sum(1 for j in result.judgments if j.status == status)


def ok_count(result: BatchJudgeResult) -> int:
    return count_status(result, "ok")


def fail_count(result: BatchJudgeResult) -> int:
    return count_status(result, "fail")


def timeout_count(result: BatchJudgeResult) -> int:
    return count_status(result, "timeout")


def runtime_error_count(result: BatchJudgeResult) -> int:
    return count_status(result, "runtime_error_stub")
