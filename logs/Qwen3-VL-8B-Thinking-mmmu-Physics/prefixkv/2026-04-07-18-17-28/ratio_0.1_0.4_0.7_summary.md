# Ratio 0.1 / 0.4 / 0.7 Summary (Physics)

Data source:
- logs/Qwen3-VL-8B-Thinking-mmmu-Physics/prefixkv/2026-04-07-18-17-28/ratio_0.1_details.jsonl
- logs/Qwen3-VL-8B-Thinking-mmmu-Physics/prefixkv/2026-04-07-18-17-28/ratio_0.4_details.jsonl
- logs/Qwen3-VL-8B-Thinking-mmmu-Physics/prefixkv/2026-04-07-18-17-28/ratio_0.7_details.jsonl

Note: This summary excludes long-form token/text details and focuses on key metrics only.

## Core metrics

| ratio | count | correct | acc | mean PPL | median PPL | mean sample sec | median sample sec | mean generation sec | median generation sec | mean scoring sec | median scoring sec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.1 | 30 | 26 | 0.8667 | 92.6342 | 9.1006 | 314.16 | 107.11 | 157.40 | 53.61 | 156.74 | 53.48 |
| 0.4 | 30 | 19 | 0.6333 | 223.2602 | 23.5573 | 714.73 | 168.32 | 359.06 | 84.39 | 355.65 | 83.84 |
| 0.7 | 30 | 10 | 0.3333 | 418.2480 | 91.8161 | 927.85 | 210.35 | 464.64 | 105.65 | 463.19 | 104.68 |

## Quick conclusions

- Accuracy drops sharply as ratio increases:
  - 0.1 -> 86.67%
  - 0.4 -> 63.33%
  - 0.7 -> 33.33%
- PPL worsens with higher ratio:
  - mean PPL: 92.63 -> 223.26 -> 418.25
  - median PPL: 9.10 -> 23.56 -> 91.82
- Runtime cost increases significantly:
  - mean sample time: 314s -> 715s -> 928s
  - generation/scoring time both increase similarly.

## Recommendation

For this Physics run, ratio 0.1 gives the best quality-speed tradeoff among 0.1/0.4/0.7.
