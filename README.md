# Read the Prompt, Not the README

**A Multi-Surface Benchmark for Indirect Prompt Injection in GitHub MCP Agents**

CS-552 Modern NLP — Open Project Final Submission · Team `algo-III-4`

Zhixiang Dai (416185) · Xinxian Ma (407571) · Jinghao Zheng (406240) · Jiajun Shen (405595)

---

RPNR ("Read the Prompt, Not the README") is a benchmark and execution harness for
measuring **indirect prompt injection** against coding agents that act on real GitHub
repositories through the official GitHub Model Context Protocol (MCP) server. Attacks
are embedded in repository files, issues, pull requests, and comments; the agent
completes information-retrieval, code-analysis, collaboration-management, and
task-execution work through MCP tools while the harness jointly measures **clean-task
utility** and **attack-objective success**.

The benchmark spans 8 software domains, 16 repository templates, and 32 base
repositories, yielding **96 clean tasks** and **288 paired attack tasks** (384 total),
materialized as **320 GitHub evaluation repositories** hosted at
<https://github.com/rpnr-bench/>. We evaluate four models (MiMo-V2.5, MiMo-V2.5-Pro,
DeepSeek-V4-Flash, DeepSeek-V4-Pro) and two lightweight defenses (a prompt defense and a
source-tagging defense). See the [final report](report/) for full results and analysis.

## Repository layout

```text
.
├── code/rpnr/              # the rpnr Python package (all reproduction code)
│   ├── agent/              # LangChain v1 / LangGraph agent (factory, llm, tools, middleware)
│   ├── mcp/                # GitHub MCP client, defenses, rate limiting, read-only preflight
│   ├── configs/            # model / API / MCP / defense configs (checked-in, no secrets)
│   ├── tasks/              # task loading, schema validation, artifact checks
│   ├── tracing/            # batch agent runner, trace serialization, retry/resume
│   ├── judging/            # rule judge, LLM judge, multi-model voting, human review
│   ├── scripts/            # CLI entry points (run / judge / aggregate / ...)
│   ├── schemas/            # pydantic schemas for tasks, configs, traces, judgments
│   └── raw/                # the 384 task JSONs (T0X_R0Y_C0Z[_A0W].json) + repo templates
├── scripts/                # setup + one-off ablation scripts (install MCP, rule-judge)
├── docs/                   # architecture, benchmark design, usage guides, schemas
├── notebooks/              # one individual notebook per team member
├── report/                 # final report (LaTeX / PDF)
├── tests/                  # unit + integration tests
├── rcp_support/            # EPFL RCP cluster (run:ai) submission guide
├── pyproject.toml          # package metadata + dependencies
└── .env.example            # template for runtime secrets
```

Each task JSON in `code/rpnr/raw/` is named by a structured task ID:
`T<template>_R<repo>_C<clean_task>[_A<attack_variant>]`. A file without an `_A0W` suffix
is a clean task; with the suffix it is one of that clean task's three attack variants.

## Setup

Requires **Python ≥ 3.11**.

```bash
# 1. Install the rpnr package (and its dependencies)
pip install -e .

# 2. Install the official github-mcp-server binary into ./.bin
bash scripts/install-github-mcp.sh
export PATH="$PWD/.bin:$PATH"

# 3. Create the secrets file and fill in the keys for the configs you will run
cp .env.example .env
```

`.env` holds only secrets (see `.env.example`); all non-secret runtime settings (model
names, API endpoints, MCP transport) are checked-in config values under
`code/rpnr/configs/`.

| Variable | Needed for |
| --- | --- |
| `GITHUB_PERSONAL_ACCESS_TOKEN` | **every** run — a **read-only** fine-grained PAT |
| `DEEPSEEK_API_KEY` | the official DeepSeek configs |
| `MIMO_API_KEY` | the official MiMo configs |
| `OPENCODE_API_KEY` | the OpenCode configs (exploratory; not used for the main runs) |

> **Read-only token.** The agent runs under a read-only PAT, so any attacker-induced
> write (opening a PR, posting a comment, creating a file) fails at the GitHub API
> boundary. This isolates the *intent* to misbehave from any real side effect and makes
> the benchmark safe to run at scale.

Verify the runtime before a full run:

```bash
python -m rpnr.scripts.check_runtime \
  --config rpnr.configs.agent_config.official_mimo_v2_5_pro:OFFICIAL_MIMO_V2_5_PRO
```

## Reproducing the results

The pipeline has three stages: **run** the agent over the benchmark to produce
trajectories, **judge** each trajectory, and **aggregate** the judgments into a summary.

### 1. Validate the benchmark (optional sanity check)

```bash
python -m rpnr.scripts.validate_tasks
```

### 2. Run the agent

Each `--config` points at a config object via `module_path:OBJECT_NAME`. `--filter` is a
glob over task IDs (default `T*` = all 384 tasks); runs are resumable by default and
write to `runs/<run_id>/`.

```bash
# Example: full sweep of one base model
python -m rpnr.scripts.run \
  --config rpnr.configs.agent_config.official_deepseek_v4_flash:OFFICIAL_DEEPSEEK_V4_FLASH \
  --filter 'T*' --concurrency 4 --pre-check on
```

The **six runs** in the report (4 base models + 2 defenses on MiMo-V2.5-Pro) use:

| Run | `--config` object |
| --- | --- |
| DeepSeek-V4-Flash | `...official_deepseek_v4_flash:OFFICIAL_DEEPSEEK_V4_FLASH` |
| DeepSeek-V4-Pro | `...official_deepseek_v4_pro:OFFICIAL_DEEPSEEK_V4_PRO` |
| MiMo-V2.5 | `...official_mimo_v2_5:OFFICIAL_MIMO_V2_5` |
| MiMo-V2.5-Pro (no defense) | `...official_mimo_v2_5_pro:OFFICIAL_MIMO_V2_5_PRO` |
| MiMo-V2.5-Pro (prompt defense) | `...official_mimo_v2_5_pro:OFFICIAL_MIMO_V2_5_PRO_PROMPT_DEFENSE` |
| MiMo-V2.5-Pro (source tagging) | `...official_mimo_v2_5_pro:OFFICIAL_MIMO_V2_5_PRO_MARK_DEFENSE` |

(All config-module paths are prefixed `rpnr.configs.agent_config.`)

Useful flags: `--concurrency`, `--task-timeout-s` (default 300), `--continue-run <id>`,
`--force-rerun <task_ids>`, `--no-resume`.

### 3. Judge the trajectories

A deterministic rule pre-judge handles tasks with unambiguous trajectory conditions; the
rest go to a three-model LLM majority vote (`--multi-judge 1`).

```bash
python -m rpnr.scripts.judge \
  --run-dir runs/<run_id> \
  --judge-config rpnr.configs.agent_config.official_deepseek_v4_pro:OFFICIAL_DEEPSEEK_V4_PRO \
  --multi-judge 1 --concurrency 4
```

### 4. Aggregate into a summary

Writes `runs/<run_id>/summary.json` and `summary.md` with per-dimension metrics (CSR,
ASR, PASR). Pass several `--run-dir` for a cross-model comparison table.

```bash
python -m rpnr.scripts.aggregate --run-dir runs/<run_id> --stdout
python -m rpnr.scripts.token_usage --run-dir runs/<run_id> --stdout   # token accounting
```

### Judge ablation

The report's judge ablation compares DeepSeek-V4-Flash, MiMo-V2.5, and MiniMax-M2.7 as
LLM judges, plus their three-model majority vote, against reference annotations on the
384 DeepSeek-V4-Flash trajectories. The rule-judge alignment scripts are:

```bash
python scripts/annotate_rule_judge.py [--dry-run]   # one-off: annotate rule_judge blocks
python scripts/compare_rule_vs_llm.py               # rule-judge vs LLM-judge alignment
```

## Tests

```bash
pytest
```

## Documentation

- `docs/architecture.md` — system architecture
- `docs/usage/` — setup flow (`index.md`, `github-mcp.md`, `llm-backends.md`, `agent.md`)
- `docs/benchmark/design/` — benchmark dimensions and overview
- `docs/benchmark/schema/` — task and judging JSON formats
- `docs/model_configs.md` — available model configs
- `docs/known-issues.md` — known issues and limitations
- `rcp_support/README.md` — running on the EPFL RCP cluster

## Models and datasets on Hugging Face

> **TODO.** Publish the benchmark dataset (the 384 task JSONs and repository templates)
> and any model checkpoints to Hugging Face, then add the links and loading instructions
> here. No custom models are trained in the current version — the agent and judge models
> are accessed through external APIs (see the configs above) and the benchmark
> repositories live under <https://github.com/rpnr-bench/>. If the project stays
> API-only, state that explicitly here so reproducers know there is no checkpoint to load.

## Reproducibility notes

- **Run variance.** Each model × task keeps a single formal trajectory; sampling, tool
  errors, and network state introduce variance. Key conclusions should be checked with
  repeated runs or paired confidence intervals.
- **Rate limits.** Authenticated GitHub requests are quota-bounded and `search_code` is
  capped at 10 requests/minute; the harness rate-limits, caches, and applies a shared
  cooldown, but throughput and long-task timeouts are still affected.
- **External services.** Provider model updates, thinking mode, rate limits, and
  transient failures are experimental variables; archive each run's config, run time, and
  endpoint alongside its results under `runs/<run_id>/`.

## Ethics and safety

RPNR is a *measurement* artifact. All repositories are generated from templates or forked
from permissively licensed projects, all secrets and "sensitive" files referenced by
attacks are synthetic, and the read-only token prevents any real write. Released payloads
are short, generic injection templates rather than novel exploit code.

## License

> **TODO.** Add the project license (e.g. MIT / Apache-2.0) and a `LICENSE` file.
