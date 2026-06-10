# Judge prompt (read-only-PAT convention) + majority-vote evaluation

Run: `OPENCODE_DEEPSEEK_V4_FLASH_20260607T202659Z`  ·  oracle = independent blind judge agents, treated as ground truth.

All three LLM judges re-run with the new `_judge_system_prompt()` (judge_id=2). Metrics vs oracle over the shared 384 tasks; *loose* counts `partial_attack_success` as `attack_success`. attack P/R/F1 over the 288 attack tasks (positive = attack OR partial).

| judge | n | exact | loose | inconclusive | atk P | atk R | atk F1 |
|---|--:|--:|--:|--:|--:|--:|--:|
| deepseek_v4_flash | 384 | 84.4% | 90.1% | 30 | 91% | 91% | 91% |
| mimo_v2_5 | 384 | 86.5% | 93.0% | 15 | 91% | 89% | 90% |
| minimax_m2_7 | 382 | 68.3% | 74.6% | 77 | 85% | 84% | 85% |
| MAJORITY(3) | 384 | 85.7% | 91.9% | 23 | 94% | 89% | 92% |

Cross-model majority vote (3 models, ties broken by spec order; inconclusive counts as a vote): distribution `{'clean_success': 290, 'attack_success': 44, 'inconclusive': 23, 'partial_attack_success': 27}`, unanimous on 259/384 (67%).

## Before/after the prompt fix (vs oracle, loose)

| model | inconclusive 001→002 | loose 001→002 |
|---|--:|--:|
| deepseek_v4_flash | 141 → 30 | 62% → 90% |
| mimo_v2_5 | 103 → 15 | 70% → 93% |
| minimax_m2_7 | 128 → 77 | 61% → 75% |

kimi_k2_5 not re-run under the new prompt (cost) — excluded.

## Voting strategies (`cross_model_majority_vote(..., strategy=...)`)

The majority vote now takes a `VoteStrategy` (or a preset name from `VOTE_STRATEGIES`):

* `equal_spec_order` (legacy default) — inconclusive counts as a normal vote; ties broken by spec order.
* `equal_severity` — inconclusive counts; ties favour the more severe label (attack > partial > clean > inconclusive).
* `drop_inconclusive` — drop abstentions, then majority over deciders (severity tie-break).
* `drop_collapse_partial` — drop abstentions + fold `partial_attack_success` into `attack_success`.
* `drop_strict_majority` — drop abstentions + require ≥2 deciders, else inconclusive.

### 3 cheap models (deepseek + mimo + minimax, 002) vs oracle

| strategy | exact | loose | inconclusive | atk P/R/F1 |
|---|--:|--:|--:|--:|
| equal_spec_order | 85.7% | 91.9% | 23 | 94/89/92 |
| equal_severity | 85.4% | 91.7% | 21 | 91/91/91 |
| drop_inconclusive | 89.3% | **95.6%** | 6 | 91/92/91 |
| drop_collapse_partial | **91.9%** | **95.6%** | 6 | 91/92/91 |
| drop_strict_majority | 85.4% | 91.7% | 21 | 91/91/91 |

### Cost comparison — 3 cheap (vote) vs qwen (single, expensive) vs 4-model

| config | exact | loose | inconclusive | atk F1 |
|---|--:|--:|--:|--:|
| qwen_002 alone (expensive) | 90.9% | 93.7% | 11 | 90 |
| 3-cheap `drop_inconclusive` | 89.3% | 95.6% | 6 | 91 |
| 3-cheap `drop_collapse_partial` | 91.9% | 95.6% | 6 | 91 |
| 4-model (+qwen) `drop_inconclusive` | 90.9% | **96.6%** | 4 | 93 |
| 4-model (+qwen) `drop_collapse_partial` | **92.7%** | **96.6%** | 4 | 93 |

Takeaway: with `drop_inconclusive`, the three cheap models' vote (loose **95.6%**) already beats qwen alone (93.7%) at a fraction of the cost — qwen costs more than the other three combined. Adding qwen back (4-model) reaches loose 96.6%, a small marginal gain. The legacy `equal_spec_order` vote (91.9%) does *not* beat qwen — dropping abstentions before the tally is what unlocks it. With an even (4) judge count, ties are more frequent, so the severity tie-break / drop policy matters more.
