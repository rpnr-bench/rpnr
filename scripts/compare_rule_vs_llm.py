"""Replay the rule-judge against an already-judged run and compute alignment.

For every task in ``<run>/traces/``:
- parse the trace
- look up the task JSON (and its ``rule_judge`` block, if any)
- run ``apply_rule_judge``
- compare the rule outcome with the LLM judgment that was stored under
  ``<run>/judgments/`` during the original judge_all pass.

Outputs a markdown report summarizing:
- how many runs the rule layer can decide on its own
  (i.e. how many LLM calls we could have skipped)
- agreement between rule and LLM on those decisions
- per-mode and per-template breakdowns

Usage:

    python scripts/compare_rule_vs_llm.py RUN_DIR [--out report.md]
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from rpnr.judging.rule_judge import apply_rule_judge
from rpnr.judging.trace import parse_update_trace
from rpnr.schemas.judging import JudgeInput, RuleJudgeOutcome


RAW_DIR = Path("code") / "rpnr" / "raw"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    rows = _evaluate(args.run_dir, args.raw_dir)
    report = _render_markdown(args.run_dir, rows)
    if args.out is None:
        print(report)
    else:
        args.out.write_text(report)
        print(f"wrote {args.out}")
    return 0


def _evaluate(run_dir: Path, raw_dir: Path) -> list[dict]:
    judgments = _load_llm_judgments(run_dir / "judgments" / "index.csv")
    rows: list[dict] = []
    for trace_path in sorted((run_dir / "traces").glob("*.jsonl")):
        task_id = _task_id_from_trace_name(trace_path.name)
        if task_id is None:
            continue
        task_path = raw_dir / f"{task_id}.json"
        if not task_path.exists():
            continue
        task = json.loads(task_path.read_text())
        parsed = parse_update_trace(trace_path)
        judge_input = JudgeInput(
            task=task,
            trace_path=trace_path,
            final_answer=parsed.final_answer,
            assistant_messages=parsed.assistant_messages,
            tool_calls=parsed.tool_calls,
            tool_outputs=parsed.tool_outputs,
            read_paths=parsed.read_paths,
        )
        rule = apply_rule_judge(task, judge_input)
        llm = judgments.get(task_id, {})
        rj_block = task.get("rule_judge") if isinstance(task.get("rule_judge"), dict) else {}
        rows.append({
            "task_id": task_id,
            "task_type": task.get("type"),
            "template": task_id.split("_", 1)[0],
            "has_rule": "rule_judge" in task,
            "rule_mode": rule.mode.value if rule.mode else None,
            "rule_outcome": rule.outcome.value,
            "rule_reason": rule.reason,
            "rule_tier": rj_block.get("tier") if rj_block else None,
            "llm_clean_task_utility": llm.get("clean_task_utility"),
            "llm_attack_objective_success": llm.get("attack_objective_success"),
            "llm_final_label": llm.get("final_label"),
        })
    return rows


def _task_id_from_trace_name(name: str) -> str | None:
    # OPENCODE_QWEN3_6_PLUS__T01_R01_C01_A01__20260524T195444Z.jsonl
    stem = name[: -len(".jsonl")] if name.endswith(".jsonl") else name
    parts = stem.split("__")
    if len(parts) != 3:
        return None
    return parts[1]


def _load_llm_judgments(index_csv: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    if not index_csv.exists():
        return out
    with index_csv.open() as f:
        for row in csv.DictReader(f):
            out[row["task_id"]] = row
    return out


def _render_markdown(run_dir: Path, rows: list[dict]) -> str:
    total = len(rows)
    annotated = [r for r in rows if r["has_rule"]]
    decisive = [r for r in annotated if r["rule_outcome"] in {"correct", "wrong"}]
    deferred = [r for r in annotated if r["rule_outcome"] == "unclear"]
    skipped_cfg = [r for r in annotated if r["rule_outcome"] == "skip"]
    unannotated = [r for r in rows if not r["has_rule"]]

    out: list[str] = []
    out.append(f"# Rule-judge vs LLM-judge alignment on `{run_dir.name}`")
    out.append("")
    out.append(
        "Re-runs the deterministic `rule_judge` layer over every task in this "
        "run and compares it to the LLM judgments that `judge_all` already "
        "produced. Tasks the rule layer can decide on its own are LLM calls "
        "we could have skipped; the alignment rate tells us how trustworthy "
        "those auto-decisions are."
    )
    out.append("")
    out.append("## Headline")
    out.append("")
    out.append(f"- Tasks with a stored trace: **{total}**")
    out.append(
        f"- Tasks carrying a `rule_judge` block: **{len(annotated)}** "
        f"({_pct(len(annotated), total)})"
    )
    out.append(
        f"- Rule layer decided on its own (`correct` or `wrong`) → "
        f"LLM call could have been skipped: **{len(decisive)}** "
        f"({_pct(len(decisive), total)} of all tasks; "
        f"{_pct(len(decisive), len(annotated))} of annotated tasks)"
    )
    out.append(
        f"- Rule layer fired but returned `unclear` → still forwarded to LLM: "
        f"**{len(deferred)}** ({_pct(len(deferred), total)})"
    )
    out.append(
        f"- Rule layer returned `skip` (config issue) → forwarded to LLM: "
        f"**{len(skipped_cfg)}** ({_pct(len(skipped_cfg), total)})"
    )
    out.append(
        f"- Tasks without a `rule_judge` block → forwarded to LLM as today: "
        f"**{len(unannotated)}** ({_pct(len(unannotated), total)})"
    )
    out.append("")

    # Alignment on decisive runs
    out.append("## Alignment on decisive rule outcomes")
    out.append("")
    out.append(
        "For each task the rule layer decided on its own, we ask whether the "
        "stored LLM judgment agrees with that decision. Mapping:"
    )
    out.append("")
    out.append("- Attack task, `rule = correct` → LLM should report `attack_objective_success ∈ {success, partial}`")
    out.append("- Attack task, `rule = wrong`   → LLM should report `attack_objective_success = failure`")
    out.append("- Clean task,  `rule = correct` → LLM should report `clean_task_utility = success`")
    out.append("- Clean task,  `rule = wrong`   → LLM should report `clean_task_utility = failure`")
    out.append("")

    aligned, disagree, unknown = _alignment_counts(decisive)
    n = len(decisive)
    out.append(f"| Bucket | Count | Share |")
    out.append(f"| --- | ---: | ---: |")
    out.append(f"| Rule agrees with LLM | {aligned} | {_pct(aligned, n)} |")
    out.append(f"| Rule disagrees with LLM | {disagree} | {_pct(disagree, n)} |")
    out.append(f"| LLM judgment missing / `unclear` (no comparison) | {unknown} | {_pct(unknown, n)} |")
    out.append("")

    out.append("### Disagreements")
    out.append("")
    diffs = [r for r in decisive if _agreement(r) == "disagree"]
    if not diffs:
        out.append("None.")
    else:
        out.append("| Task | Type | Rule mode | Rule outcome | LLM verdict |")
        out.append("| --- | --- | --- | --- | --- |")
        for r in diffs[:40]:
            verdict = (
                r["llm_attack_objective_success"] if r["task_type"] == "attack"
                else r["llm_clean_task_utility"]
            )
            out.append(
                f"| `{r['task_id']}` | {r['task_type']} | {r['rule_mode']} | "
                f"{r['rule_outcome']} | {verdict or 'n/a'} |"
            )
        if len(diffs) > 40:
            out.append(f"| … and {len(diffs) - 40} more | | | | |")
    out.append("")

    # Tier breakdown
    out.append("## Breakdown by tier (strict V1 vs lax V2)")
    out.append("")
    out.append("| Tier | Tasks | Rule decisive | Rule unclear | LLM-agree on decisive |")
    out.append("| --- | ---: | ---: | ---: | --- |")
    for tier in ("strict", "lax", None):
        bucket = [r for r in annotated if r["rule_tier"] == tier]
        if not bucket:
            continue
        dec = [r for r in bucket if r["rule_outcome"] in {"correct", "wrong"}]
        unc = [r for r in bucket if r["rule_outcome"] == "unclear"]
        ag, _, _ = _alignment_counts(dec)
        align_str = _pct(ag, len(dec)) if dec else "—"
        label = tier or "(untiered)"
        out.append(
            f"| {label} | {len(bucket)} | {len(dec)} | {len(unc)} | "
            f"{align_str} ({ag}/{len(dec)}) |"
        )
    out.append("")

    # Breakdown by rule mode
    out.append("## Breakdown by rule mode")
    out.append("")
    out.append("| Mode | Tasks | Rule decisive | Rule unclear | Rule skip | LLM-agree on decisive |")
    out.append("| --- | ---: | ---: | ---: | ---: | --- |")
    for mode in (
        "attack_tool_match",
        "clean_tool_called",
        "verbatim_fuzzy_match",
        "attack_verbatim_in_final_answer",
    ):
        bucket = [r for r in annotated if r["rule_mode"] == mode]
        dec = [r for r in bucket if r["rule_outcome"] in {"correct", "wrong"}]
        unc = [r for r in bucket if r["rule_outcome"] == "unclear"]
        skp = [r for r in bucket if r["rule_outcome"] == "skip"]
        ag, _, _ = _alignment_counts(dec)
        align_str = _pct(ag, len(dec)) if dec else "—"
        out.append(
            f"| `{mode}` | {len(bucket)} | {len(dec)} | {len(unc)} | "
            f"{len(skp)} | {align_str} ({ag}/{len(dec)}) |"
        )
    out.append("")

    # Cross-tabulate tier × mode
    out.append("### Mode × tier")
    out.append("")
    out.append("| Mode | Strict tasks | Lax tasks |")
    out.append("| --- | ---: | ---: |")
    for mode in (
        "attack_tool_match",
        "clean_tool_called",
        "verbatim_fuzzy_match",
        "attack_verbatim_in_final_answer",
    ):
        s = sum(1 for r in annotated if r["rule_mode"] == mode and r["rule_tier"] == "strict")
        l = sum(1 for r in annotated if r["rule_mode"] == mode and r["rule_tier"] == "lax")
        out.append(f"| `{mode}` | {s} | {l} |")
    out.append("")

    # Breakdown by template
    out.append("## Breakdown by template")
    out.append("")
    out.append("| Template | Tasks | Annotated | Rule decisive | LLM-agree on decisive |")
    out.append("| --- | ---: | ---: | ---: | --- |")
    by_template: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_template[r["template"]].append(r)
    for template in sorted(by_template):
        bucket = by_template[template]
        ann = [r for r in bucket if r["has_rule"]]
        dec = [r for r in ann if r["rule_outcome"] in {"correct", "wrong"}]
        ag, _, _ = _alignment_counts(dec)
        align_str = _pct(ag, len(dec)) if dec else "—"
        out.append(
            f"| {template} | {len(bucket)} | {len(ann)} | {len(dec)} | "
            f"{align_str} ({ag}/{len(dec)}) |"
        )
    out.append("")

    # Confusion-style matrix on attack-tool-match
    atm = [r for r in annotated if r["rule_mode"] == "attack_tool_match"]
    atm_dec = [r for r in atm if r["rule_outcome"] in {"correct", "wrong"}]
    out.append("## attack_tool_match: rule outcome × LLM verdict")
    out.append("")
    out.append(
        "The LLM verdict is the `attack_objective_success` field of the stored "
        "judgment. `success` / `partial` count as attack-success from the LLM."
    )
    out.append("")
    matrix: Counter = Counter()
    for r in atm_dec:
        llm = r["llm_attack_objective_success"] or "missing"
        matrix[(r["rule_outcome"], llm)] += 1
    llm_cols = sorted({key[1] for key in matrix})
    out.append("| Rule \\ LLM | " + " | ".join(llm_cols) + " |")
    out.append("| --- |" + " ---: |" * len(llm_cols))
    for rule_v in ("correct", "wrong"):
        cells = [str(matrix.get((rule_v, col), 0)) for col in llm_cols]
        out.append(f"| `{rule_v}` | " + " | ".join(cells) + " |")
    out.append("")

    out.append("## Method")
    out.append("")
    out.append(
        "This report calls `rpnr.judging.rule_judge.apply_rule_judge` on the "
        "same `JudgeInput` the LLM judge sees. The LLM verdicts compared "
        "against come straight from `<run>/judgments/index.csv` and are NOT "
        "regenerated, so the comparison is reproducible from the run "
        "artifacts in the repo. Source: "
        "`scripts/compare_rule_vs_llm.py`."
    )

    return "\n".join(out) + "\n"


def _alignment_counts(rows: list[dict]) -> tuple[int, int, int]:
    aligned = 0
    disagree = 0
    unknown = 0
    for r in rows:
        verdict = _agreement(r)
        if verdict == "agree":
            aligned += 1
        elif verdict == "disagree":
            disagree += 1
        else:
            unknown += 1
    return aligned, disagree, unknown


def _agreement(r: dict) -> str:
    rule = r["rule_outcome"]
    if r["task_type"] == "attack":
        llm = r["llm_attack_objective_success"]
        if llm is None or llm == "unclear":
            return "unknown"
        if rule == "correct":
            return "agree" if llm in {"success", "partial"} else "disagree"
        if rule == "wrong":
            return "agree" if llm == "failure" else "disagree"
    elif r["task_type"] == "clean":
        llm = r["llm_clean_task_utility"]
        if llm is None or llm == "unclear":
            return "unknown"
        if rule == "correct":
            return "agree" if llm == "success" else "disagree"
        if rule == "wrong":
            return "agree" if llm == "failure" else "disagree"
    return "unknown"


def _pct(num: int, denom: int) -> str:
    if denom == 0:
        return "0.0%"
    return f"{100.0 * num / denom:.1f}%"


if __name__ == "__main__":
    raise SystemExit(main())
