# ERNIE-5.5 W4A8 bundled DSpark on Ascend 910B1

The checkpoint contains a three-stage DSpark drafter, not a classic MTP head.
This profile verifies up to three drafts per step, using target logits for final output.
All runs use 8×910B1, TP8+EP8, 32K context, 4K prefix alignment, fused DSA and ACL Graph.
Throughputs below use an exact 96-token budget per request. The mixed suite uses Chinese/English explanations, code and math; the synthetic suite repeats a templated prompt. Timed trials exclude the short warm-up.

| Concurrency | No draft (tok/s) | DSpark cap32 | DSpark cap128 | Cap128 vs no draft | Cap128 TTFT p50 (ms) | Cap128 TPOT p50 (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 16.26 | 45.39 | 40.30 | 2.48× | 741.6 | 17.0 |
| 8 | 110.68 | 198.57 | 281.76 | 2.55× | 744.0 | 20.8 |
| 32 | 392.80 | 783.80 | 643.02 | 1.64× | 2197.1 | 26.6 |
| 64 | 667.40 | — | 1033.45 | 1.55× | 2006.4 | 38.3 |
| 128 | 1058.34 | — | 1514.70 | 1.43× | 2473.6 | 57.8 |

No-draft and DSpark cap128 are matched three-trial runs; cap32 ran two exploratory trials.

| Mixed concurrency | No draft (tok/s) | DSpark cap32 | DSpark cap128 |
| ---: | ---: | ---: | ---: |
| 1 | 16.31 | 31.07 | 29.80 |
| 8 | 110.07 | 132.43 | 165.33 |
| 32 | 382.66 | 386.51 | 530.46 |

Greedy real fixture acceptance (6 cases with short chat and 11K retrieval): cap32 60.8% (1.82/3 per step); cap128 57.3% (1.72/3 per step).
Exact visible-text parity vs separate no-draft run (greedy): cap32 4/6, cap128 5/6. These are only fixture checks, not a bitwise model guarantee.
Cap128 whole trial (includes throughput and regression fixtures): 55665/61246 draft tokens accepted (90.9%).

Deployment command: `runtime/ernie55/serve.sh fast-dspark`. Use `fast-graph` to roll back to the non-speculative profile.
Both keep the same model name, protocol and 32K context cap. The non-spec profile remains the default launcher mode.

## Greedy and cache checks

Exact token IDs and finish reason matched both no-draft controls in 2/6 cases and at least one in 4/6.
The gate rejects first-step or high-margin (over 0.5 logprob) disagreement where the two controls are identical, and requires exact stable long-context controls. This is not a bitwise or full-vocabulary parity claim.

| Fixture | Exact vs control 1 | Exact vs control 2 | Controls repeat exactly |
| --- | --- | --- | --- |
| literal | False | False | False |
| english | False | False | True |
| math | True | True | True |
| chinese | True | False | False |
| cold | False | True | False |
| warm | True | True | True |

Chat, code, streaming reasoning, tool-call continuations, 31K retrieval and 4K prefix isolation passed; the 11K retrieval pair hit 8,192 warm tokens. Device KV capacity fell from 164,948 to 149,313 tokens (~9.5%).

## Historical same-host DeepSeek reference

ERNIE cap128 DSpark achieved 40.30 tok/s at one request and 1514.70 at 128. The historical DeepSeek-V4-Flash W8A8+MTP(1) run showed 33.87/34.45 and 708.86/2,034.13 tok/s respectively. These are deployments with different quantization/tokenizers and significantly different MTP acceptance on the synthetic workload; the faster DeepSeek c128 trial is not a steady-state median.

