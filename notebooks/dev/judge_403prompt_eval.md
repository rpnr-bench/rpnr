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

qwen3_6_plus and kimi_k2_5 not re-run under the new prompt (cost) — excluded.
