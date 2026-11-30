# ERNIE-5.5 W4A8 throughput tuning (8 x Ascend 910B1)

Selected `TP8 + EP8`, max sequences 128, ACL full decode batch captures through 128,
32K maximum context, 4K prefix-cache alignment. Fused SWA/DSA merge enabled: `true`.
The throughput workload uses synchronized requests with approximately 104 prompt tokens and
96 output tokens each; numbers below are medians of full-output trials. The first line of each
JSONL is a warm-up and is excluded. TTFT and TPOT are p50 in milliseconds.

| Concurrency | TP8 max-seqs32 tok/s | TP8 max-seqs128 reference merge tok/s | Selected tok/s | Selected TTFT | Selected TPOT | TP4 DP2 reference merge tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 15.91 | 15.96 | 16.15 | 422.8 | 58.1 | 14.93 |
| 8 | 100.62 | 101.31 | 111.18 | 847.3 | 63.6 | 96.46 |
| 32 | 306.58 | 297.35 | 377.80 | 1254.4 | 72.2 | 321.50 |
| 64 | 310.14 | 455.59 | 663.51 | 1342.1 | 81.9 | 562.63 |
| 128 | 304.12 | 599.86 | 1062.68 | 1828.1 | 101.0 | 653.29 |

TP4 DP2 is an optional bulk profile, not the default. It improved high-concurrency
throughput in the trial but had variable throughput at concurrency 128, and the unpinned
8.9K second chat turn had zero prefix hits. TP8 keeps prefix locality transparently.

The Triton single-row index-merge kernel preserves the reference sort order and the suffix-only
`-1` indices required by the Ascend SFA kernel. It avoids the general runtime int32 sort,
which dispatches to AiCPU on 910B. Inputs outside the validated contiguous int32
2048-top-k / 128-window geometry use the original merge. Only context lengths within
exact FP32 integer range can use the fused path. `throughput_dsa_kernel.log` records
bitwise production-kernel comparisons on 910B for several shapes; high-level regression is
in `throughput_dsa_{chat,multiturn,long,prefix,load,logits_ab}.log`.

Use `./serve.sh fast-graph`. To disable the index-merge kernel without reverting batching,
set `ERNIE55_DSA_FUSED_MERGE=false` before restarting. To reproduce the old throughput
baseline, also set `ERNIE55_MAX_NUM_SEQS=32`. To run the tested TP4 data-parallel bulk
profile, set `ERNIE55_TP_SIZE=4 ERNIE55_DP_SIZE=2 ERNIE55_MAX_NUM_SEQS=64
ERNIE55_DSA_FUSED_MERGE=false`; each replica has its own KV cache.

## Numerical and functional validation

The earlier 32-sequence service was not a precision control for the fused
128-sequence candidate. In fresh same-config runs, two repeats of the reference
merge agree at 83/86 fixed-prefix top-1 positions. The initial fused run versus
the three references agrees at 81–83/86 and matches all seven first-token top-1s.
Shared-logprob median absolute deltas are 0.09747 (reference repeats) versus
0.09917 (fused vs reference). The two fused disagreements where all three
references agreed are low-margin (<0.2 logprob) in both modes. This is not
whole-model bitwise parity or an accuracy benchmark.

`dsa_replay_exact.py` tests both production merges in the same replay graph with
mutating inputs, all positions in the supported 32K serving window, holes, and
4K-prefill/tiny-decode shapes. The int32 merge outputs are bitwise equal.
Chat/stream/reasoning/tool calls, 31K retrieval, and 8,192-token reuse on the
8.9K chat second turn passed. `throughput_recheck*` contains the post-restart
functional, first-token, and throughput confirmation.
