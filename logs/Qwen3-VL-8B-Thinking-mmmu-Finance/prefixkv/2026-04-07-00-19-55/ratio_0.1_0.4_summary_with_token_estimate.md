# Ratio 0.1 / 0.4 Summary (Finance)

Data source:
- logs/Qwen3-VL-8B-Thinking-mmmu-Finance/prefixkv/2026-04-07-00-19-55/ratio_0.1_details.jsonl
- logs/Qwen3-VL-8B-Thinking-mmmu-Finance/prefixkv/2026-04-07-00-19-55/ratio_0.4_details.jsonl

Note:
- This summary excludes long-form token content itself.
- Current jsonl has no explicit token fields (such as prompt_tokens/completion_tokens).
- Token values below are rough estimates from text length: estimated_tokens ~= char_count / 4.

## Core metrics

| ratio | count | correct | acc | mean PPL | median PPL | mean sample sec | median sample sec | mean generation sec | median generation sec | mean scoring sec | median scoring sec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.1 | 30 | 23 | 0.7667 | 185.0412 | 9.2943 | 619.78 | 162.80 | 310.45 | 81.55 | 309.30 | 81.24 |
| 0.4 | 30 | 12 | 0.4000 | 255.0445 | 62.2658 | 1366.49 | 2328.62 | 684.14 | 1165.96 | 682.33 | 1162.65 |

## Average tokens (estimated)

| ratio | avg prompt chars | avg prompt words | avg prompt tokens (est) | avg output chars | avg output words | avg output tokens (est) |
|---|---:|---:|---:|---:|---:|---:|
| 0.1 | 616.13 | 100.63 | 154.03 | 30401.23 | 5306.23 | 7600.31 |
| 0.4 | 616.13 | 100.63 | 154.03 | 54876.57 | 10185.67 | 13719.14 |

## Quick conclusions

- 0.1 has better quality-speed tradeoff than 0.4 in this Finance run.
- 0.4 shows much longer outputs (estimated tokens significantly higher), while accuracy drops.

## About ratio 0.7

- Only `ratio_0.7.log` exists in this folder; `ratio_0.7_details.jsonl` is missing.
- So accuracy/PPL/token averages for 0.7 cannot be computed from current detailed records.
