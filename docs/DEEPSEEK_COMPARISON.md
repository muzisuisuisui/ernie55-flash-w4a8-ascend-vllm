# SAME HOST: ERNIE-5.5 W4A8 vs DeepSeek-V4-Flash W8A8 + MTP(1)

8 × Ascend 910B1 sequentially, TP8+EP8 for both, max 128 running sequences,
4096 batched tokens and 32K context limit. Same synchronized salted prompt
workload, same exact 96 output tokens/request; medians exclude the warm-up
(ERNIE: three trials per row; DeepSeek: two). DeepSeek ran the historical
`DeepSeekV4-flash-0731-openeuler` image with
FlashComm1/DSA-CP/overlap and MTP(1); ERNIE used the fused DSA merge and
no speculation. Both used full-decode graph. Tokenizers, quantization
and runtime versions differ. The prompts are salted and shorter than
ERNIE’s prefix-cache block, so cache reuse is not being benchmarked.
This measures deploy configurations, not model-only FLOPs.

| Concurrent | ERNIE tok/s | DS tok/s | ERNIE / DS | ERNIE TTFT p50 ms | DS TTFT p50 ms | ERNIE TPOT p50 ms | DS TPOT p50 ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 16.15 | 34.16 | 47.28% | 422.8 | 469.4 | 58.1 | 24.6 |
| 8 | 111.18 | 66.42 | 167.38% | 847.3 | 6871.3 | 63.6 | 55.9 |
| 32 | 377.80 | 582.10 | 64.90% | 1254.4 | 2577.9 | 72.2 | 42.1 |
| 64 | 663.51 | 811.91 | 81.72% | 1342.1 | 2566.5 | 81.9 | 82.0 |
| 128 | 1062.68 | 1371.50 | 77.48% | 1828.1 | 2883.3 | 101.0 | 90.3 |

DeepSeek shows a large first-to-second-trial difference at larger
batches. Its two-trial median mixes those regimes; use the separate
trials below, and do not interpret the single repeat as a steady-state median.

| Concurrent | ERNIE tok/s (all trials) | DeepSeek tok/s (trial 1 / 2) |
| ---: | ---: | ---: |
| 1 | 16.15 / 16.14 / 16.16 | 33.87 / 34.45 |
| 8 | 111.18 / 111.92 / 105.74 | 51.47 / 81.38 |
| 32 | 377.80 / 397.22 / 359.70 | 322.55 / 841.65 |
| 64 | 663.51 / 657.11 / 667.64 | 379.79 / 1244.03 |
| 128 | 1030.69 / 1094.90 / 1062.68 | 708.86 / 2034.13 |

Prompt medians (ERNIE / DS, by row): 104/102, 105/104, 104/106, 105/104, 104/102.
DeepSeek MTP accepted 22372/22372 draft tokens (100.0%) across this synthetic benchmark. This acceptance rate does not generalize to chat or code workloads.

Raw fixtures: `throughput_dsa.jsonl`, `deepseek_throughput.jsonl`, `deepseek_spec_metrics.txt`.
