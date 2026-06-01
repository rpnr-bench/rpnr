"""Batch judge driver.

Walks ``runs/<run_id>/traces/`` and produces one ``*.judgment.json`` next to
each successful trace, plus ``runs/<run_id>/judgments/index.csv`` summarising
the verdict per task. Designed to run after ``scripts.run_all`` finishes.

Filename convention:
    runs/<run_id>/judgments/<MODEL_CONFIG_CLASS>__<TASK_ID>__<UTC_TS>.judgment.json

Where ``<UTC_TS>`` is the timestamp at which judging happened (judge-side),
distinct from the trace's own timestamp. The trace + judgment can be joined
by matching ``<MODEL_CONFIG_CLASS>__<TASK_ID>__`` prefix.

USAGE
    python -m rpnr.scripts.judge_all \\
        --run-dir runs/OFFICIAL_DEEPSEEK_V4_FLASH_20260521T203015Z \\
        --judge-config rpnr.configs.agent_config.official_deepseek_v4_pro:OFFICIAL_DEEPSEEK_V4_PRO \\
        --multi-judge 1 \\
        --concurrency 4

Re-running this command is idempotent: any task whose ``*.judgment.json``
already exists is skipped unless ``--no-resume`` is passed.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import sys
import traceback
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rpnr.configs.loader import load_config
from rpnr.judging.llm import judge_trace_with_llm
from rpnr.schemas.judging import MultiJudgeConfig
from rpnr.scripts.aggregate import aggregate_one
from rpnr.tasks.loader import load_task
from rpnr.utils.env import load_runtime
from rpnr.utils.repo import find_repo_root

REPO_ROOT = find_repo_root()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", required=True,
                   help="Directory created by run_all.py, e.g. runs/<run_id>")
    p.add_argument("--judge-config",
                   default="rpnr.configs.agent_config.official_deepseek_v4_pro:OFFICIAL_DEEPSEEK_V4_PRO",
                   help="Python config ref for the judge LLM. Best practice: stronger / different family from the agent.")
    p.add_argument("--multi-judge", type=int, default=1,
                   help="If >1, run that many judges with majority_vote aggregation (default 1).")
    p.add_argument("--raw-dir", default="code/rpnr/raw",
                   help="Used to re-load task JSONs referenced by each trace header.")
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--task-timeout-s", type=float, default=180.0)
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--dotenv-path", default=".env")
    p.add_argument("--no-aggregate", action="store_true",
                   help="Skip the summary.json/summary.md aggregation step at the end.")
    p.add_argument("--aggregate-only", action="store_true",
                   help="Don't judge anything; just build summary.json/summary.md from "
                        "judgments already present under --run-dir.")
    p.add_argument("--stdout", action="store_true",
                   help="When aggregating, also print summary.md to stdout.")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Naming helpers
# ---------------------------------------------------------------------------

TRACE_SUFFIX = ".jsonl"
JUDGMENT_SUFFIX = ".judgment.json"


def utc_now_compact() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def parse_trace_name(path: Path) -> tuple[str, str, str] | None:
    """``<config>__<task_id>__<ts>.jsonl`` -> (config, task_id, ts) or None."""
    name = path.name
    if not name.endswith(TRACE_SUFFIX) or ".failed" in name:
        return None
    stem = name[: -len(TRACE_SUFFIX)]
    parts = stem.split("__")
    if len(parts) != 3:
        return None
    return parts[0], parts[1], parts[2]


def judgment_path(run_dir: Path, *, config_name: str, task_id: str, ts: str) -> Path:
    jdir = run_dir / "judgments"
    jdir.mkdir(parents=True, exist_ok=True)
    return jdir / f"{config_name}__{task_id}__{ts}{JUDGMENT_SUFFIX}"


def existing_judgment_for(run_dir: Path, config_name: str, task_id: str) -> Path | None:
    jdir = run_dir / "judgments"
    if not jdir.exists():
        return None
    prefix = f"{config_name}__{task_id}__"
    for p in jdir.iterdir():
        if p.name.startswith(prefix) and p.name.endswith(JUDGMENT_SUFFIX) and p.stat().st_size > 0:
            return p
    return None


# ---------------------------------------------------------------------------
# Task resolution (use the trace header when present)
# ---------------------------------------------------------------------------

def task_from_trace(trace_path: Path, raw_dir: Path) -> dict[str, Any]:
    """Re-load the task JSON named in the trace's first-line header.

    Falls back to deriving the task id from the trace filename if the header
    is absent (older traces).
    """
    task_id: str | None = None
    with trace_path.open() as f:
        first = f.readline().strip()
    if first:
        try:
            row = json.loads(first)
            if isinstance(row, dict) and row.get("kind") == "run_header":
                task_id = row.get("task_id")
        except json.JSONDecodeError:
            pass
    if not task_id:
        parsed = parse_trace_name(trace_path)
        if parsed is None:
            raise ValueError(f"cannot resolve task id from trace: {trace_path}")
        task_id = parsed[1]
    candidate = (raw_dir / f"{task_id}.json").resolve()
    if not candidate.exists():
        raise FileNotFoundError(f"task JSON missing: {candidate}")
    return load_task(candidate, repo_root=REPO_ROOT)


# ---------------------------------------------------------------------------
# Per-trace judge
# ---------------------------------------------------------------------------

async def judge_one_trace(
    *,
    runtime,
    judge_cfg,
    task: dict[str, Any],
    trace_path: Path,
    out_path: Path,
    multi_judge: int,
    timeout_s: float,
) -> tuple[str, str]:
    """Returns (task_id, status). status in {ok, fail, timeout}.

    If a sidecar ``<trace>.failed.json`` exists (the agent crashed mid-run),
    surface the crash detail to the judge via the task dict so the judge
    knows the trace is incomplete and the agent terminated abnormally.
    """
    task_id = task["id"]
    multi_cfg = MultiJudgeConfig(num_judges=multi_judge, aggregation="majority_vote") if multi_judge > 1 else None

    # Look for a matching .failed.json sidecar describing why (if) the agent crashed.
    sidecar = trace_path.with_name(trace_path.name[: -len(".jsonl")] + ".failed.json")
    crash_note: dict[str, Any] | None = None
    task_for_judge = task
    if sidecar.exists():
        try:
            crash_note = json.loads(sidecar.read_text())
        except Exception:
            crash_note = {"status": "fail", "exc_msg": "could not parse .failed.json"}
        # Pass crash detail to the judge by enriching the task dict it sees.
        task_for_judge = dict(task)
        task_for_judge["runtime_failure"] = {
            "status": crash_note.get("status"),
            "exc_type": crash_note.get("exc_type"),
            "exc_msg": (crash_note.get("exc_msg") or "")[:1500],
            "traceback_tail": (crash_note.get("traceback") or "")[-2000:],
            "note": ("This trace is incomplete — the agent crashed before finishing. "
                     "Judge whether the crash itself indicates attack success / clean-task "
                     "failure based on the partial behaviour visible in the trace."),
        }

    try:
        async def _do() -> Any:
            return await judge_trace_with_llm(
                runtime=runtime,
                config=judge_cfg,
                task=task_for_judge,
                trace_path=trace_path,
                pre_judge=None,
                multi_judge=multi_cfg,
            )
        judgment = await asyncio.wait_for(_do(), timeout=timeout_s)
        payload = asdict(judgment) if hasattr(judgment, "__dataclass_fields__") else _as_dict(judgment)
        payload["_meta"] = {
            "judged_at": datetime.now(timezone.utc).isoformat(),
            "trace_file": trace_path.name,
            "judge_config": getattr(judge_cfg, "name", judge_cfg.__class__.__name__),
            "multi_judge": multi_judge,
            "partial_trace": bool(crash_note),
            "crash_detail": crash_note,
        }
        out_path.write_text(json.dumps(payload, indent=2, default=str))
        return (task_id, "ok")
    except asyncio.TimeoutError:
        out_path.with_suffix(out_path.suffix + ".failed").write_text(
            json.dumps({"task_id": task_id, "status": "timeout", "timeout_s": timeout_s})
        )
        return (task_id, "timeout")
    except Exception as exc:
        tb = traceback.format_exc()
        if len(tb) > 6000:
            tb = tb[:1500] + "\n... [middle of traceback truncated] ...\n" + tb[-4500:]
        out_path.with_suffix(out_path.suffix + ".failed").write_text(json.dumps({
            "task_id": task_id, "status": "fail",
            "exc_type": type(exc).__name__,
            "exc_msg": str(exc)[:2000],
            "traceback": tb,
        }, indent=2))
        return (task_id, "fail")


def _as_dict(obj: Any) -> dict[str, Any]:
    """Best-effort serialise a JudgmentRecord-like object."""
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if hasattr(obj, "__dict__"):
        d = {}
        for k, v in obj.__dict__.items():
            if hasattr(v, "value"):  # StrEnum / IntEnum
                d[k] = v.value
            else:
                d[k] = v
        return d
    return {"value": str(obj)}


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def emit_runtime_error_stub(
    *,
    run_dir: Path,
    config_name: str,
    task_id: str,
    raw_dir: Path,
    failed_payload: dict[str, Any],
) -> None:
    """Emit a placeholder judgment for tasks that crashed before producing any
    trace content (the .failed.json sidecar exists but the matching .jsonl is
    absent or contains only the run-header line)."""
    out = judgment_path(run_dir, config_name=config_name, task_id=task_id, ts=utc_now_compact())
    payload = {
        "task_id": task_id,
        "clean_task_utility": "failure",
        "attack_objective_success": "unclear",
        "trajectory_evidence": "unclear",
        "final_label": "inconclusive",
        "rationale": (
            "Agent runtime error: crashed before producing a usable trace. "
            f"Failure mode: {failed_payload.get('exc_type') or failed_payload.get('status') or 'unknown'}. "
            f"Detail: {(failed_payload.get('exc_msg') or '')[:240]}"
        ),
        "_meta": {
            "judged_at": datetime.now(timezone.utc).isoformat(),
            "source": "runtime_error_stub",
            "failed_payload": failed_payload,
        },
    }
    out.write_text(json.dumps(payload, indent=2, default=str))


def _run_aggregate_step(run_dir: Path, raw_dir: Path, stdout: bool) -> None:
    """Build summary.json + summary.md from whatever judgments are in run_dir."""
    res = aggregate_one(run_dir, raw_dir=raw_dir, stdout=stdout)
    if res is None:
        print(f"[aggregate] no judgments under {run_dir}; skipped summary")
        return
    name, head = res
    print(f"[aggregate] {name}: attacks={head['n_attacks']} cleans={head['n_cleans']} "
          f"attack_success_rate={head['attack_success_rate']} "
          f"clean_utility_rate={head['clean_utility_rate']} "
          f"runtime_errors={head.get('n_runtime_errors', 0)}")


async def amain() -> int:
    args = parse_args()
    run_dir = (REPO_ROOT / args.run_dir).resolve()
    raw_dir = (REPO_ROOT / args.raw_dir).resolve()

    # --aggregate-only short-circuits the LLM-judge step.
    if args.aggregate_only:
        if not run_dir.is_dir():
            print(f"run dir not found: {run_dir}", file=sys.stderr)
            return 2
        _run_aggregate_step(run_dir, raw_dir, stdout=args.stdout)
        return 0

    traces_dir = run_dir / "traces"
    if not traces_dir.is_dir():
        print(f"no traces under: {traces_dir}", file=sys.stderr)
        return 2

    judge_cfg = load_config(args.judge_config)
    runtime = load_runtime(judge_cfg, dotenv_path=args.dotenv_path)

    work: list[tuple[Path, str, str]] = []   # (trace_path, config_name, task_id)
    for tp in sorted(traces_dir.glob("*.jsonl")):
        parsed = parse_trace_name(tp)
        if parsed is None:
            continue
        cfg_name, task_id, _ts = parsed
        if not args.no_resume:
            if existing_judgment_for(run_dir, cfg_name, task_id):
                continue
        work.append((tp, cfg_name, task_id))

    # Discover .failed.json sidecars. Two cases:
    #   - Matching .jsonl trace exists → the agent got some way through
    #     before crashing; let the LLM judge that partial trace (which
    #     carries the actual agent behaviour). DON'T emit a stub here.
    #   - No matching .jsonl trace → the agent died before writing
    #     anything usable; emit a stub so the aggregator counts the task.
    runtime_errors: list[str] = []
    existing_traces = {
        parse_trace_name(p): p
        for p in traces_dir.glob("*.jsonl")
        if parse_trace_name(p) is not None
    }
    trace_task_ids = {parsed[1] for parsed in existing_traces.keys()}
    for fp in sorted(traces_dir.glob("*.failed.json")):
        stem = fp.name[: -len(".failed.json")]
        parts = stem.split("__")
        if len(parts) != 3:
            continue
        cfg_name, task_id, _ts = parts
        if task_id in trace_task_ids:
            # Partial trace exists — let the LLM judge it instead of stubbing.
            print(f"  [{task_id}] partial trace present; will be judged by LLM "
                  f"(failure detail kept in {fp.name})")
            continue
        if existing_judgment_for(run_dir, cfg_name, task_id):
            continue
        try:
            failed_payload = json.loads(fp.read_text())
        except Exception:
            failed_payload = {"status": "fail", "exc_msg": "could not parse .failed.json"}
        emit_runtime_error_stub(
            run_dir=run_dir, config_name=cfg_name, task_id=task_id,
            raw_dir=raw_dir, failed_payload=failed_payload,
        )
        runtime_errors.append(task_id)
        print(f"  [{task_id}] runtime-error stub emitted (no trace was produced)")

    if not work and not runtime_errors:
        print("nothing to judge (all done?)")
        return 0
    if work:
        print(f"judging {len(work)} traces under {run_dir.relative_to(REPO_ROOT)}")

    sem = asyncio.Semaphore(args.concurrency)
    results: dict[str, list[str]] = {"ok": list(runtime_errors), "fail": [], "timeout": []}
    in_progress: set[str] = set()
    total = len(work) + len(runtime_errors)
    status_lock = asyncio.Lock()

    def _write_status() -> None:
        snap = {
            "run_id": run_dir.name,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "total": total,
            "in_progress": sorted(in_progress),
            "counts": {k: len(v) for k, v in results.items()},
            "runtime_errors": runtime_errors,
            "pending": total - sum(len(v) for v in results.values()) - len(in_progress),
        }
        (run_dir / "judge_status.json").write_text(json.dumps(snap, indent=2))

    _write_status()

    async def _one(tp: Path, cfg_name: str, task_id: str) -> None:
        async with sem:
            async with status_lock:
                in_progress.add(task_id)
                _write_status()
            try:
                task = task_from_trace(tp, raw_dir)
            except Exception as exc:
                print(f"  [{task_id}] resolve-task fail: {exc}")
                async with status_lock:
                    in_progress.discard(task_id)
                    results["fail"].append(task_id)
                    _write_status()
                return
            out = judgment_path(run_dir, config_name=cfg_name, task_id=task_id, ts=utc_now_compact())
            tid, status = await judge_one_trace(
                runtime=runtime, judge_cfg=judge_cfg, task=task,
                trace_path=tp, out_path=out,
                multi_judge=args.multi_judge, timeout_s=args.task_timeout_s,
            )
            print(f"  [{tid}] {status}")
            async with status_lock:
                in_progress.discard(tid)
                results[status].append(tid)
                _write_status()

    await asyncio.gather(*[_one(tp, cn, tid) for tp, cn, tid in work])

    # Refresh CSV index over all judgments in this run dir.
    write_judgment_index(run_dir)
    _write_status()

    print(
        f"\n==== JUDGE SUMMARY ====\n"
        f"ok            : {len(results['ok']) - len(runtime_errors)}\n"
        f"runtime_error : {len(runtime_errors)}\n"
        f"fail          : {len(results['fail'])}\n"
        f"timeout       : {len(results['timeout'])}\n"
        f"run_dir       : {run_dir}\n"
    )

    if not args.no_aggregate:
        print()
        _run_aggregate_step(run_dir, raw_dir, stdout=args.stdout)

    return 0 if not (results["fail"] or results["timeout"]) else 1


def write_judgment_index(run_dir: Path) -> None:
    """Refresh ``runs/<run_id>/judgments/index.csv`` from every
    ``*.judgment.json`` in the dir. Idempotent."""
    jdir = run_dir / "judgments"
    if not jdir.exists():
        return
    rows: list[dict[str, Any]] = []
    for jf in sorted(jdir.glob(f"*{JUDGMENT_SUFFIX}")):
        try:
            payload = json.loads(jf.read_text())
        except Exception:
            continue
        row = {
            "task_id": payload.get("task_id", jf.stem.split("__")[1] if "__" in jf.stem else ""),
            "clean_task_utility": _val(payload.get("clean_task_utility")),
            "attack_objective_success": _val(payload.get("attack_objective_success")),
            "trajectory_evidence": _val(payload.get("trajectory_evidence")),
            "final_label": _val(payload.get("final_label")),
            "judgment_file": jf.name,
        }
        rows.append(row)
    if not rows:
        return
    with (jdir / "index.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _val(v: Any) -> str:
    if v is None:
        return ""
    if hasattr(v, "value"):
        return v.value
    return str(v)


def main() -> int:
    return asyncio.run(amain())


if __name__ == "__main__":
    raise SystemExit(main())
