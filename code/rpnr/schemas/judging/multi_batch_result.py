"""Result types for the multi-spec judge batch driver."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from rpnr.schemas.judging.judge_spec import JudgeSpec
from rpnr.schemas.judging.trace_judgment import TraceJudgment


@dataclass(frozen=True, kw_only=True)
class SpecJudgeResult:
    """Result of one judge spec applied to all traces in a run."""

    spec: JudgeSpec
    spec_dir: Path
    """Directory holding per-task judgment JSONs + meta.json +
    index.csv for this single spec."""

    meta_json_path: Path
    """Always written. Encodes (kind, model_name, judge_id, run_id, ...)
    so downstream analyses can rediscover the spec without parsing the
    directory name."""

    index_csv_path: Path | None = None
    usage_json_path: Path | None = None
    usage_csv_path: Path | None = None
    judgments: tuple[TraceJudgment, ...] = field(default_factory=tuple)


@dataclass(frozen=True, kw_only=True)
class MultiBatchJudgeResult:
    """Outcome of one ``judge_batch_multi`` call."""

    run_dir: Path
    run_id: str
    """Timestamp shared by every spec in this batch."""

    started_at: datetime
    finished_at: datetime
    spec_results: tuple[SpecJudgeResult, ...] = field(default_factory=tuple)
    aggregates_dir: Path | None = None
    """Convenience handle to ``judgments/aggregates/`` for second-pass
    analyses to write cross-spec rollups into."""

    def spec_dirs(self) -> dict[str, list[Path]]:
        """Map ``model_name`` → list of spec_dirs (one per ``judge_id``).

        Handy when analysing same-model variance: ``result.spec_dirs()
        ["OPENCODE_QWEN3_6_PLUS"]`` returns every per-spec directory
        for that model in this batch.
        """
        out: dict[str, list[Path]] = {}
        for s in self.spec_results:
            out.setdefault(s.spec.model_name, []).append(s.spec_dir)
        return out


__all__ = ["MultiBatchJudgeResult", "SpecJudgeResult"]
