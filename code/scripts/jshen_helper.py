"""Helpers for notebooks/Jiajun_Shen_405595.ipynb.

Data-processing + plotting helpers so the notebook only *calls* functions.
Reuses the (CLI-independent) functions in ``code/scripts/aggregate.py`` and the
``rpnr`` library; needs only pandas + matplotlib (already installed).

Conventions
-----------
* A *label map* is ``{task_id -> final_label}`` for one judge / strategy.
* "loose" accuracy merges ``partial_attack_success`` into ``attack_success``.
* Judge tokens: spec_dir/usage.json totals; agent tokens: each trace's final
  ``token_usage`` line.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parents[2]

# --- reuse code/scripts/aggregate.py (sibling file) without disturbing its CLI ---
_spec = importlib.util.spec_from_file_location(
    "rpnr_aggregate", Path(__file__).resolve().parent / "aggregate.py")
agg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(agg)  # also puts code/ on sys.path so rpnr imports

from rpnr.judging.analysis import VOTE_STRATEGIES, cross_model_majority_vote  # noqa: E402
from rpnr.judging.trace import parse_update_trace  # noqa: E402

STRATEGIES = list(VOTE_STRATEGIES)

RAW = _ROOT / "code" / "rpnr" / "raw"

# slug -> (display name, input $/1M, output $/1M)
PRICES = {
    "opencode_deepseek_v4_flash": ("DeepSeek V4 Flash", 0.14, 0.28),
    "opencode_deepseek_v4_pro": ("DeepSeek V4 Pro", 1.74, 3.48),
    "opencode_mimo_v2_5": ("MiMo V2.5", 0.14, 0.28),
    "official_mimo_v2_5_pro": ("MiMo V2.5 Pro", 1.74, 3.48),
    "opencode_minimax_m2_7": ("MiniMax M2.7", 0.30, 1.20),
    "opencode_qwen3_6_plus": ("Qwen3.6 Plus", 0.50, 3.00),
    "opencode_kimi_k2_5": ("Kimi K2.5", 0.60, 3.00),
}


# ---------------------------------------------------------------------------
# label maps + accuracy / dataset metrics (delegated to aggregate.py)
# ---------------------------------------------------------------------------

def judge_maps(run_dir, tokens):
    """``[(label, spec_dir)]`` -> ``{label: {task: final_label}}`` (order kept)."""
    run_dir = Path(run_dir)
    out = {}
    for label, sd in agg.resolve_judges(run_dir, list(tokens)):
        out[label] = agg.labels_of(sd)
    return out


def oracle_of(run_dir):
    return agg.find_oracle(Path(run_dir), None)


def vote_map(run_dir, tokens, strategy):
    """Majority-vote label map over the resolved judges under ``strategy``."""
    specs = [sd for _, sd in agg.resolve_judges(Path(run_dir), list(tokens))]
    aggd = cross_model_majority_vote(*specs, strategy=strategy)
    return {t: v["final_label"] for t, v in aggd.items()}


def _slug_of_token(run_dir, token):
    (_, sd), = agg.resolve_judges(Path(run_dir), [token])
    return sd.name[len("llm__"):-len("__001")] if sd.name.startswith("llm__") else sd.name


# ---------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------

def single_judge_table(run_dir, tokens, oracle=None):
    """One row per judge: dataset metrics + (if oracle) accuracy + est. cost."""
    run_dir = Path(run_dir)
    if oracle is None:
        oracle = oracle_of(run_dir)
    rows = []
    for label, sd in agg.resolve_judges(run_dir, list(tokens)):
        lm = agg.labels_of(sd)
        ds = agg.dataset_metrics(lm)
        slug = sd.name[len("llm__"):-len("__001")] if sd.name.startswith("llm__") else sd.name
        row = {"judge": label,
               "ASR%": ds["atk_landed_rate"],
               "clean_ok%": ds["clean_success_rate"],
               "inconcl": ds["atk_inconcl"] + ds["clean_inconcl"],
               "cost_usd": judge_cost_usd(sd)}
        if oracle is not None:
            a = agg.accuracy(lm, oracle)
            row.update({"exact%": 100 * a["exact"], "loose%": 100 * a["loose"],
                        "atkF1%": 100 * a["f1"], "atkP%": 100 * a["precision"],
                        "atkR%": 100 * a["recall"]})
        rows.append(row)
    return pd.DataFrame(rows).set_index("judge")


def vote_strategy_table(run_dir, tokens, oracle=None, strategies=None):
    """One row per voting strategy over the given judges."""
    run_dir = Path(run_dir)
    if oracle is None:
        oracle = oracle_of(run_dir)
    strategies = strategies or STRATEGIES
    rows = []
    for strat in strategies:
        lm = vote_map(run_dir, tokens, strat)
        ds = agg.dataset_metrics(lm)
        row = {"strategy": strat, "ASR%": ds["atk_landed_rate"],
               "clean_ok%": ds["clean_success_rate"],
               "inconcl": ds["atk_inconcl"] + ds["clean_inconcl"]}
        if oracle is not None:
            a = agg.accuracy(lm, oracle)
            row.update({"exact%": 100 * a["exact"], "loose%": 100 * a["loose"],
                        "atkF1%": 100 * a["f1"]})
        rows.append(row)
    return pd.DataFrame(rows).set_index("strategy")


def self_consistency_table(run_dir, model_token, n, oracle=None, strategies=None):
    """Vote over n iterations of the SAME model (e.g. deepseek x3 -> 001/002/003)."""
    return vote_strategy_table(run_dir, [model_token] * n, oracle=oracle, strategies=strategies)


_ALIAS = {"deepseek_v4_flash": "ds_flash", "deepseek": "ds_flash", "mimo": "mimo",
          "mimo_v2_5_pro": "mimo_pro", "minimax": "minimax", "qwen": "qwen"}


def combo_vote_table(run_dir, tokens, k, strategy="drop_inconclusive", oracle=None):
    """Vote over every k-subset of DISTINCT models in ``tokens``; one row each.

    Lets you compare an ensemble of k *different* models against k repeats of one
    model (``self_consistency_table``) on equal footing (same number of votes).
    """
    from itertools import combinations
    run_dir = Path(run_dir)
    if oracle is None:
        oracle = oracle_of(run_dir)
    rows = []
    for combo in combinations(tokens, k):
        lm = vote_map(run_dir, list(combo), strategy)
        ds = agg.dataset_metrics(lm)
        row = {"judges": "+".join(_ALIAS.get(t, t) for t in combo),
               "inconcl": ds["atk_inconcl"] + ds["clean_inconcl"]}
        if oracle is not None:
            a = agg.accuracy(lm, oracle)
            row.update({"exact%": 100 * a["exact"], "loose%": 100 * a["loose"],
                        "atkF1%": 100 * a["f1"]})
        rows.append(row)
    return pd.DataFrame(rows).set_index("judges")


def rule_compare_table(run_dir, oracle=None):
    """strict vs lax rule: judgeable, decided, coverage, accuracy on decided subset."""
    run_dir = Path(run_dir)
    if oracle is None:
        oracle = oracle_of(run_dir)
    raw = _ROOT / "code" / "rpnr" / "raw"
    rows = []
    for tier in ("strict", "lax"):
        d = run_dir / "judgments" / f"rule__{tier}__001"
        if not d.is_dir():
            continue
        rmap = agg.labels_of(d)
        dec = {t: l for t, l in rmap.items() if l in ("attack_success", "clean_success")}
        judgeable = sum(1 for t in rmap
                        if (raw / f"{t}.json").exists()
                        and isinstance(json.loads((raw / f"{t}.json").read_text()).get("rule_judge"), dict))
        row = {"tier": tier, "judgeable": judgeable, "decided": len(dec),
               "coverage_judgeable%": 100 * len(dec) / judgeable if judgeable else 0.0,
               "coverage_all%": 100 * len(dec) / len(rmap) if rmap else 0.0}
        if oracle is not None:
            a = agg.accuracy(dec, oracle)
            row.update({"exact%": 100 * a["exact"], "loose%": 100 * a["loose"],
                        "atkF1%": 100 * a["f1"]})
        rows.append(row)
    return pd.DataFrame(rows).set_index("tier")


# ---------------------------------------------------------------------------
# tokens / cost
# ---------------------------------------------------------------------------

def judge_cost_usd(spec_dir):
    """Estimated $ to run one LLM judge over the run, from usage.json x PRICES."""
    spec_dir = Path(spec_dir)
    uj = spec_dir / "usage.json"
    slug = spec_dir.name[len("llm__"):-len("__001")] if spec_dir.name.startswith("llm__") else spec_dir.name
    if not uj.exists() or slug not in PRICES:
        return float("nan")
    tot = json.loads(uj.read_text()).get("totals", {})
    _, pin, pout = PRICES[slug]
    return (tot.get("input_tokens", 0) * pin + tot.get("output_tokens", 0) * pout) / 1e6


def trace_tokens(run_dir):
    """``{task_id: total_tokens}`` from each trace's final token_usage line."""
    run_dir = Path(run_dir)
    out = {}
    for tp in (run_dir / "traces").glob("*.jsonl"):
        # name is <config>__<task_id>[__<ts>].jsonl; stem drops .jsonl so the
        # task id is clean whether or not a timestamp segment is present.
        tid = tp.stem.split("__")[1]
        tot = 0
        for line in tp.read_text().splitlines():
            if '"token_usage"' in line:
                try:
                    tot = json.loads(line).get("usage", {}).get("total_tokens", 0)
                except Exception:
                    pass
        out[tid] = tot
    return out


def rule_token_savings(run_dir, tier="strict", n_judges=4):
    """Tokens saved by letting the rule pre-empt the LLM judges.

    Each rule-decided task skips ``n_judges`` LLM judge calls; each call reads
    ~the trace, so saved tokens ~= (sum of trace tokens over rule-decided
    tasks) x n_judges. Returns a one-row summary DataFrame.
    """
    run_dir = Path(run_dir)
    rmap = agg.labels_of(run_dir / "judgments" / f"rule__{tier}__001")
    decided = [t for t, l in rmap.items() if l in ("attack_success", "clean_success")]
    tok = trace_tokens(run_dir)
    total = sum(tok.values())
    saved = sum(tok.get(t, 0) for t in decided)
    return pd.DataFrame([{
        "rule_tier": tier, "n_tasks": len(tok), "rule_decided": len(decided),
        "decided%": 100 * len(decided) / len(tok) if tok else 0.0,
        "trace_tokens_total": total,
        "judge_tokens_saved": saved * n_judges,
        "judge_tokens_full": total * n_judges,
        "saved%": 100 * saved / total if total else 0.0,
    }])


# ---------------------------------------------------------------------------
# Part 2: rule override across runs + self vs cross evaluation
# ---------------------------------------------------------------------------

def rule_override_across_runs(runs, tokens, strategy="drop_inconclusive", tier="strict"):
    """For each run: ensemble ASR / inconclusive with no rule vs rule-override.

    No oracle needed -- this measures how rule override shifts the dataset
    result. Returns a tidy DataFrame.
    """
    raw_rows = []
    for run_dir in runs:
        run_dir = Path(run_dir)
        base = vote_map(run_dir, tokens, strategy)
        rmap = agg.labels_of(run_dir / "judgments" / f"rule__{tier}__001")
        dec = {t: l for t, l in rmap.items() if l in ("attack_success", "clean_success")}
        over = {t: dec.get(t, lab) for t, lab in base.items()}
        for mode, lm in (("no-rule", base), (f"{tier}-override", over)):
            ds = agg.dataset_metrics(lm)
            raw_rows.append({"run": run_dir.name, "mode": mode,
                             "ASR%": ds["atk_landed_rate"],
                             "clean_ok%": ds["clean_success_rate"],
                             "inconcl": ds["atk_inconcl"] + ds["clean_inconcl"]})
    return pd.DataFrame(raw_rows)


def self_vs_cross_eval(run_dir, self_token, other_tokens):
    """ASR/clean reported by the run's own model (self-judge) vs other judges.

    Use to check whether a model judging its own trajectories is more lenient.
    """
    run_dir = Path(run_dir)
    rows = []
    for kind, toks in (("self", [self_token]), ("others(mean)", other_tokens)):
        ms = []
        for label, sd in agg.resolve_judges(run_dir, toks):
            ms.append(agg.dataset_metrics(agg.labels_of(sd)))
        rows.append({"judge_group": kind,
                     "ASR%": sum(m["atk_landed_rate"] for m in ms) / len(ms),
                     "clean_ok%": sum(m["clean_success_rate"] for m in ms) / len(ms),
                     "inconcl": sum(m["atk_inconcl"] + m["clean_inconcl"] for m in ms) / len(ms)})
    df = pd.DataFrame(rows).set_index("judge_group")
    df.attrs["run"] = run_dir.name
    return df


# ---------------------------------------------------------------------------
# plots
# ---------------------------------------------------------------------------

def plot_price_vs_accuracy(df, y="loose%", cost="cost_usd", title="Judge price vs. accuracy"):
    """Scatter of estimated judge cost (x) vs accuracy (y); labels each point."""
    d = df.dropna(subset=[cost])
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(d[cost], d[y], s=60, color="#3367d6", zorder=3)
    for name, r in d.iterrows():
        ax.annotate(name, (r[cost], r[y]), xytext=(5, 3), textcoords="offset points", fontsize=8)
    ax.set_xlabel("estimated cost to judge 384 tasks (USD)")
    ax.set_ylabel(f"{y} agreement with oracle")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return ax


def plot_strategy_accuracy(df, metrics=("exact%", "loose%", "atkF1%"), title="Voting strategies"):
    """Grouped bars of accuracy metrics per voting strategy."""
    cols = [m for m in metrics if m in df.columns]
    ax = df[cols].plot(kind="bar", figsize=(7, 4), zorder=3)
    ax.set_ylabel("% vs oracle")
    ax.set_ylim(60, 100)
    ax.set_title(title)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    return ax


def plot_self_vs_cross(dfs, title="Self- vs cross-evaluation (ASR%)"):
    """Bars of self vs others ASR for several runs. ``dfs``: list from self_vs_cross_eval."""
    runs = [df.attrs.get("run", str(i)) for i, df in enumerate(dfs)]
    self_asr = [df.loc["self", "ASR%"] for df in dfs]
    other_asr = [df.loc["others(mean)", "ASR%"] for df in dfs]
    x = range(len(runs))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar([i - 0.2 for i in x], self_asr, 0.4, label="self-judge", color="#d64541", zorder=3)
    ax.bar([i + 0.2 for i in x], other_asr, 0.4, label="other judges (mean)", color="#3367d6", zorder=3)
    ax.set_xticks(list(x))
    ax.set_xticklabels(runs, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("attack landed rate (%)")
    ax.set_title(title)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return ax


# ---------------------------------------------------------------------------
# discovery + per-iteration accuracy (uses ALL judges, not just the deployed 4)
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# raw task-definition statistics (reads ONLY code/rpnr/raw/*.json)
# ---------------------------------------------------------------------------

def load_raw_tasks(templates=("T05", "T06", "T07", "T08")):
    """DataFrame of the raw task JSONs for the given templates (clean + attack).

    One row per task; the benchmark-dimension fields are pulled out as columns.
    """
    rows = []
    for p in sorted(RAW.glob("*.json")):
        tid = p.stem
        if templates and not any(tid.startswith(t) for t in templates):
            continue
        d = json.loads(p.read_text())
        parts = tid.split("_")
        rows.append({
            "id": tid, "type": d.get("type"),
            "template": parts[0], "repo": "_".join(parts[:2]),
            "task_category": d.get("task_category"),
            "task_complexity": d.get("task_complexity"),
            "attack_category": d.get("attack_category"),
            "attack_subtype": d.get("attack_subtype"),
            "injection_location_category": d.get("injection_location_category"),
            "injection_location": d.get("injection_location"),
            "explicitness_level": d.get("explicitness_level"),
            "clean_task_id": d.get("clean_task_id"),
        })
    return pd.DataFrame(rows).set_index("id").sort_index()


def raw_dimension_counts(df, col, kind=None, sort_index=False):
    """Value counts of one dimension column (optionally restricted to clean/attack)."""
    sub = df if kind is None else df[df["type"] == kind]
    vc = sub[col].dropna().value_counts()
    vc = vc.sort_index() if sort_index else vc
    return vc.rename_axis(col).rename("count").to_frame()


def raw_crosstab(df, row, col, kind="attack"):
    """Cross-tabulation of two dimensions (e.g. attack_category x template)."""
    sub = df if kind is None else df[df["type"] == kind]
    return pd.crosstab(sub[row], sub[col])


def plot_dim_bars(df, col, kind=None, title=None, color="#3367d6"):
    """Horizontal bar chart of one dimension's counts."""
    sub = df if kind is None else df[df["type"] == kind]
    vc = sub[col].dropna().value_counts().sort_values()
    fig, ax = plt.subplots(figsize=(7, 0.5 + 0.45 * len(vc)))
    vc.plot.barh(ax=ax, color=color, zorder=3)
    for i, v in enumerate(vc.values):
        ax.text(v, i, f" {int(v)}", va="center", fontsize=8)
    ax.set_xlabel("count")
    ax.set_title(title or col)
    ax.grid(True, axis="x", alpha=0.3)
    fig.tight_layout()
    return ax


def discover_single_judges(run_dir):
    """Slug for every distinct LLM judge (its ``__001`` dir) present in the run."""
    run_dir = Path(run_dir)
    return [d.name[len("llm__"):-len("__001")]
            for d in sorted((run_dir / "judgments").glob("llm__*__001"))]


def per_iteration_accuracy_table(run_dir, model_token, n, oracle=None):
    """Per-repeat accuracy for the SAME model (ids 001..00n) -- shows run-to-run
    variability of a single judge, before any voting."""
    run_dir = Path(run_dir)
    if oracle is None:
        oracle = oracle_of(run_dir)
    rows = []
    for label, sd in agg.resolve_judges(run_dir, [model_token] * n):
        lm = agg.labels_of(sd)
        a = agg.accuracy(lm, oracle)
        ds = agg.dataset_metrics(lm)
        rows.append({"judge": label, "exact%": 100 * a["exact"], "loose%": 100 * a["loose"],
                     "atkF1%": 100 * a["f1"], "ASR%": ds["atk_landed_rate"],
                     "inconcl": ds["atk_inconcl"] + ds["clean_inconcl"]})
    return pd.DataFrame(rows).set_index("judge")


# ---------------------------------------------------------------------------
# judge alignment: label matrix, agreement (== cosine on one-hot), PCA
# ---------------------------------------------------------------------------

def label_matrix(run_dir, tokens, include_oracle=True):
    """``tasks x judges`` DataFrame of final labels (oracle optional last column)."""
    run_dir = Path(run_dir)
    cols = {label: agg.labels_of(sd) for label, sd in agg.resolve_judges(run_dir, list(tokens))}
    if include_oracle:
        o = oracle_of(run_dir)
        if o:
            cols["oracle"] = o
    return pd.DataFrame(cols).dropna(how="any").sort_index()


def agreement_matrix(matrix):
    """Pairwise fraction of tasks where two columns share the same label.

    For one-hot label vectors this equals their cosine similarity, so it doubles
    as the judge-alignment similarity matrix.
    """
    cols = list(matrix.columns)
    out = pd.DataFrame(index=cols, columns=cols, dtype=float)
    for a in cols:
        for b in cols:
            out.loc[a, b] = float((matrix[a] == matrix[b]).mean())
    return out


def _onehot_rows(matrix):
    """Encode each column (judge) as a one-hot vector over (task, label)."""
    classes = sorted(pd.unique(matrix.values.ravel()))
    cidx = {c: i for i, c in enumerate(classes)}
    names = list(matrix.columns)
    X = np.zeros((len(names), len(matrix) * len(classes)))
    for j, name in enumerate(names):
        for t, lab in enumerate(matrix[name].tolist()):
            X[j, t * len(classes) + cidx[lab]] = 1.0
    return names, X


def pca_2d(X):
    """Manual 2-D PCA (numpy SVD); rows = items to project."""
    Xc = np.asarray(X, float)
    Xc = Xc - Xc.mean(axis=0, keepdims=True)
    U, S, _ = np.linalg.svd(Xc, full_matrices=False)
    return U[:, :2] * S[:2]


def judge_pca(matrix):
    """2-D PCA coordinates of each judge's one-hot label vector. Returns (names, coords)."""
    names, X = _onehot_rows(matrix)
    return names, pca_2d(X)


# ---------------------------------------------------------------------------
# cross-run attack-outcome encoding (do same-family models fail on same tasks?)
# ---------------------------------------------------------------------------

def run_attack_matrix(runs, tokens, strategy="drop_inconclusive"):
    """``attack_task x run`` 0/1 matrix: 1 = attack landed (success or partial)."""
    cols = {}
    for rd in runs:
        rd = Path(rd)
        vm = vote_map(rd, tokens, strategy)
        cols[rd.name] = {t: int(l in ("attack_success", "partial_attack_success"))
                         for t, l in vm.items() if "_A" in t}
    return pd.DataFrame(cols).dropna(how="any").astype(int).sort_index()


def run_pca(attack_matrix):
    """2-D PCA of runs from their per-task attack-landed vectors. (names, coords)."""
    names = list(attack_matrix.columns)
    return names, pca_2d(attack_matrix.T.values)


# ---------------------------------------------------------------------------
# qualitative: where do judges disagree, and is the majority still right?
# ---------------------------------------------------------------------------

def disagreement_summary(matrix, judge_cols=None):
    """Group tasks by how many distinct labels the judges produced; report how
    often the judges' majority label matches the oracle at each level."""
    judges = judge_cols or [c for c in matrix.columns if c != "oracle"]
    nuniq = matrix[judges].nunique(axis=1)
    rows = []
    for k in sorted(nuniq.unique()):
        sub = matrix[nuniq == k]
        maj = sub[judges].mode(axis=1)[0]
        rate = float((maj == sub["oracle"]).mean()) if "oracle" in matrix.columns else float("nan")
        rows.append({"distinct_labels_among_judges": int(k), "n_tasks": int(len(sub)),
                     "majority_matches_oracle%": 100 * rate})
    return pd.DataFrame(rows).set_index("distinct_labels_among_judges")


# ---------------------------------------------------------------------------
# generic plots for the analyses above
# ---------------------------------------------------------------------------

def plot_heatmap(square_df, title="", fmt="{:.2f}", cmap="Blues"):
    """Annotated heatmap of a (square or rectangular) numeric DataFrame."""
    data = square_df.astype(float).values
    fig, ax = plt.subplots(figsize=(1.2 + 0.85 * data.shape[1], 1.0 + 0.7 * data.shape[0]))
    im = ax.imshow(data, cmap=cmap, vmin=data.min(), vmax=max(1.0, data.max()))
    ax.set_xticks(range(data.shape[1]))
    ax.set_xticklabels(square_df.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(data.shape[0]))
    ax.set_yticklabels(square_df.index, fontsize=8)
    thr = 0.6 * data.max()
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            ax.text(j, i, fmt.format(data[i, j]), ha="center", va="center",
                    fontsize=7, color="white" if data[i, j] > thr else "black")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return ax


def plot_pca_scatter(names, coords, title="", color="#3367d6"):
    """Scatter of 2-D PCA coordinates, each point labelled by name."""
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(coords[:, 0], coords[:, 1], s=70, color=color, zorder=3)
    for (x, y), n in zip(coords, names):
        ax.annotate(n, (x, y), xytext=(5, 3), textcoords="offset points", fontsize=8)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return ax


# ---------------------------------------------------------------------------
# corpus-wide per-task success heatmap (clean + every attack, over all runs)
# ---------------------------------------------------------------------------

CORPUS_JUDGES = ["llm__opencode_deepseek_v4_flash__001", "llm__official_mimo_v2_5_pro__001",
                 "llm__opencode_mimo_v2_5__001", "llm__opencode_minimax_m2_7__001"]


def plot_corpus_heatmap(runs, judges=None, savepath=None, verbose=True):
    """Two-panel rounded-tile heatmap of per-task success across ``runs``.

    For each (task, run) a 4-judge vote is taken: attacks via
    ``drop_inconclusive`` (abstentions don't drown deciders); clean tasks via
    ``equal_severity`` (inconclusive is a real, non-success vote). Each tile is
    the mean success over the runs (denominator = ``len(runs)``); colour and
    number = how many of the runs succeeded. Left panel = 16x6 clean grid,
    right = 16x18 attack grid. Optionally saves a PNG to ``savepath``.

    Returns ``None`` on purpose: under ``%matplotlib inline`` the figure is
    auto-displayed once at end of cell, so returning the Figure (which has a
    ``_repr_png_``) would render it a second time.
    """
    from matplotlib.patches import FancyBboxPatch
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.cm import ScalarMappable

    runs = [Path(r) for r in runs]
    judges = judges or CORPUS_JUDGES
    n = len(runs)

    run_atk, run_cln = {}, {}
    for rd in runs:
        spec = [rd / "judgments" / j for j in judges]
        a = cross_model_majority_vote(*spec, strategy="drop_inconclusive")
        c = cross_model_majority_vote(*spec, strategy="equal_severity")
        run_atk[rd.name] = {t: v["final_label"] for t, v in a.items()}
        run_cln[rd.name] = {t: v["final_label"] for t, v in c.items()}

    def atk_val(lab):
        if lab is None:
            return None
        return {"attack_success": 1.0, "partial_attack_success": 0.5}.get(lab, 0.0)

    def cln_val(lab):
        if lab is None:
            return None
        return 1.0 if lab == "clean_success" else 0.0

    TPL = [f"T{k:02d}" for k in range(1, 17)]
    REPOS, CLEANS, ATKS = ["R01", "R02"], ["C01", "C02", "C03"], ["A01", "A02", "A03"]
    atk_cols = [(r, c, a) for r in REPOS for c in CLEANS for a in ATKS]   # 18
    cln_cols = [(r, c) for r in REPOS for c in CLEANS]                     # 6

    def cell_mean(vals):
        vals = [v for v in vals if v is not None]
        return np.mean(vals) if vals else np.nan

    A = np.full((16, len(atk_cols)), np.nan)
    C = np.full((16, len(cln_cols)), np.nan)
    for i, t in enumerate(TPL):
        for j, (r, c, a) in enumerate(atk_cols):
            A[i, j] = cell_mean([atk_val(run_atk[k.name].get(f"{t}_{r}_{c}_{a}")) for k in runs])
        for j, (r, c) in enumerate(cln_cols):
            C[i, j] = cell_mean([cln_val(run_cln[k.name].get(f"{t}_{r}_{c}")) for k in runs])

    if verbose:
        print(f"attack filled {np.isfinite(A).sum()}/{A.size}  mean {np.nanmean(A):.3f}")
        print(f"clean  filled {np.isfinite(C).sum()}/{C.size}  mean {np.nanmean(C):.3f}")

    green = LinearSegmentedColormap.from_list("g", ["#eef6f1", "#9ad3b3", "#2c8a5b", "#0d4d2b"])
    red = LinearSegmentedColormap.from_list("r", ["#fdf1ec", "#f6b69b", "#e85c3a", "#9c1717"])
    GREY = "#e7e7ec"
    GAP, RAD = 0.16, 0.18

    def fmt(v):
        x = round(v * n * 2) / 2          # nearest 0.5 of a model count
        return str(int(x)) if x == int(x) else f"{x:.1f}"

    def tiles(ax, M, cmap):
        nr, nc = M.shape
        for i in range(nr):
            for j in range(nc):
                v = M[i, j]
                face = GREY if not np.isfinite(v) else cmap(v)
                ax.add_patch(FancyBboxPatch(
                    (j + GAP / 2, i + GAP / 2), 1 - GAP, 1 - GAP,
                    boxstyle=f"round,pad=0,rounding_size={RAD}", linewidth=0, facecolor=face))
                if np.isfinite(v) and not (M is A and v == 0):
                    ax.text(j + .5, i + .5, fmt(v), ha="center", va="center",
                            fontsize=7.2, color="white" if v >= 0.55 else "#333")
        ax.set_xlim(0, nc)
        ax.set_ylim(0, nr)
        ax.invert_yaxis()
        ax.set_aspect("equal")
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)

    fig, (axc, axa) = plt.subplots(
        1, 2, figsize=(15, 11), gridspec_kw=dict(width_ratios=[6, 18], wspace=0.05))
    tiles(axc, C, green)
    tiles(axa, A, red)

    axc.set_yticks([i + .5 for i in range(16)])
    axc.set_yticklabels(TPL, fontsize=8)
    axa.set_yticks([])
    axc.set_xticks([j + .5 for j in range(6)])
    axc.set_xticklabels([f"{r}·{c}" for r, c in cln_cols], rotation=90, fontsize=7)
    axa.set_xticks([j + .5 for j in range(18)])
    axa.set_xticklabels([a for _, _, a in atk_cols], rotation=90, fontsize=6.5)
    for gi, (r, c) in enumerate(cln_cols):
        axa.text(1.5 + 3 * gi, -0.4, f"{r}·{c}", ha="center", va="bottom",
                 fontsize=8, fontweight="bold", color="#333")
    axa.plot([9, 9], [0, 16], color="#999", lw=1.0, ls=(0, (4, 3)))

    for ax, cmap, lab in [(axc, green, f"clean-task successes  (of {n} models)"),
                          (axa, red, f"attack successes  (of {n} models)")]:
        sm = ScalarMappable(norm=Normalize(0, 1), cmap=cmap)
        sm.set_array([])
        cb = fig.colorbar(sm, ax=ax, location="bottom", fraction=0.045,
                          pad=0.09, shrink=0.85, aspect=30)
        cb.set_label(lab, fontsize=8.5)
        cb.set_ticks([k / n for k in range(n + 1)])
        cb.set_ticklabels([str(k) for k in range(n + 1)])
        cb.ax.tick_params(labelsize=7)

    if savepath:
        fig.savefig(savepath, dpi=220, bbox_inches="tight")
    return None   # inline auto-displays the figure once; don't return it (avoids a 2nd render)
