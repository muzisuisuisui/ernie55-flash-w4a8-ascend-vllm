# ERNIE-5.5-Flash-Preview W4A8 on Ascend 910B (`vllm-ascend:v0.32.0rc1`)

Complete **quantization recipe, `vllm v0.32.0` + `vllm-ascend v0.32.0rc1` patches, Ascend 910B CANN `hc_pre` kernel fix, Layer-Tuple KV cache aliasing (up to 1M context), DSpark speculative decoding optimization, and serving/benchmark scripts** for **ERNIE-5.5-Flash-Preview (W4A8_DYNAMIC)** on **8 × Ascend 910B (64 GB)**.

> **ModelScope 量化配方与模型卡片**：[muzisuisuisui/ERNIE-5.5-Flash-Preview-W4A8-Ascend](https://modelscope.cn/models/muzisuisuisui/ERNIE-5.5-Flash-Preview-W4A8-Ascend)

---

## Key Capabilities & Verified Improvements (8 × 910B1, TP8 + EP8)

1. **Full ERNIE-5.5 Model & Quantization Support (`Ernie5_5_MoeForCausalLM`)**
   - 43-layer hybrid **HCA C128** (37 layers, `Compressor` + sliding window 128) + **DSA** (6 layers `[7,14,21,28,35,42]`, `index_topk=2048`) + **Latent MoE** (512 experts, Top-10, `SituAndMul`) + **mHC** (`hc_mult=4`) + **MultiMax** LM head (`vocab_size=201,216`).
   - Mixed-precision Ascend quantization: **69,120** `W4A8_DYNAMIC` matrices (`mean_cos=0.9900`) + **471** `W8A8_DYNAMIC` matrices (`mean_cos=0.99996`) + **1,235** `FLOAT` tensors (**151.58 GiB**, ~22.27 GiB/card).
2. **Ascend 910B Kernel & Attention Precision Fixes**
   - **`hc_pre` 910B Kernel Fix** (`patches/hc_pre_ernie55_910b.patch`): fixes `Sqrt(mean(x^2)) + eps` vs `Sqrt(mean(x^2) + eps)` ordering in `hc_pre_m_k_split_core.h` via an isolated `ASCEND_CUSTOM_OPP_PATH` overlay.
   - **Triton Fused SWA+TopK Index Merge** (`dsa_merge.py`): removes AiCPU `int32` fallback sort on DSA layers.
   - **`VHAPostMix` & `o_gate` Fixes**: exact tuple handling and group output projection.
3. **DSpark Bundled 3-Layer Speculative Decoding (`width=4`, `mode=3` + `npugraph_ex`)**
   - `@support_torch_compile` (`mode=3`, `FULL_DECODE_ONLY`, `enable_npugraph_ex`, `enable_cpu_binding`), custom op `vllm::ernie55_mla_forward` for Dynamo capture safety.
   - Eliminated redundant eager draft metadata rebuilds (`supports_decode_metadata_update = True`) and no-op `update_full_graph_params` sync in `DFlashAclGraphManager`.
   - Stacked `context_wkv_proj` (`MergedColumnParallelLinear`) across the 3 DSpark stages.
4. **Layer-Tuple KV Cache Aliasing + Split Contiguous DSA KV (`cache_config.py` + `attn_utils.py`)**
   - Replaced per-layer independent `KVCacheTensor` allocation (`12.29 MB/block`) with **Layer-Tuple Physical Aliasing** + **4-per-slot C128 packing** + **split contiguous DSA NoPE (`131,072 B`) / RoPE (`16,384 B`)** (eliminating `npu_kv_rmsnorm_rope_cache` capture OOM spikes).
   - **32K context (`S=8`)**: KV capacity increased **2.86×** (`149,646` → **`427,582` tokens**, `13.05×` max concurrency at 32K).
   - **1M context (`max_model_len=1,048,576`, `S=6`)**: **`2,971,458` tokens** (`2.83×` concurrency at 1M context on a single 8×910B node!).
5. **Streaming Tool-Call Parser (`ernie5_5/parser.py`)**
   - Registers `ernie5` reasoning/tool parser and fixes null-prefix argument extender compatibility (`_ernie5_arg_value_extender`) for streaming multi-parameter tool calls.

---

## Verified Performance Summary (8 × Ascend 910B1)

| Mode (`width` / Config) | `c=1` Throughput (96 out) | `c=1` Decode TPOT | `c=32` | `c=128` | KV Capacity (`32K` Concurrency) |
|---|---:|---:|---:|---:|---:|
| No-Draft Baseline (`fast-graph`) | 16.26 tok/s | 57.8 ms | 392.80 tok/s | 1,058.34 tok/s | 164,948 tok (`~5.0×`) |
| Initial DSpark (`width=3`, `mode=0`) | 40.30 tok/s | 17.0 ms | 643.02 tok/s | 1,514.70 tok/s | 149,313 tok (`4.56×`) |
| **Optimized DSpark (`width=4`, `mode=3` + `npugraph_ex` + KV Aliasing)** | **51.60 tok/s** | **11.36 ms (88.0 tok/s decode)** | **901.74 tok/s** | **1,639.09 tok/s** | **427,582 tok (`13.05×`)** |
| **1M Context DSpark (`max_model_len=1048576`)** | — | — | — | — | **2,971,458 tok (`2.83×` @ 1M)** |

> See [`docs/DSPARK.md`](docs/DSPARK.md), [`docs/THROUGHPUT.md`](docs/THROUGHPUT.md), and [`docs/DEEPSEEK_COMPARISON.md`](docs/DEEPSEEK_COMPARISON.md) for detailed logs and comparisons.

---

## Repository Structure

```text
.
├── README.md
├── LICENSE
├── patches/
│   ├── vllm-v0.32.0-ernie55.patch            # Patch for vllm @ v0.32.0 (5df63a72)
│   ├── vllm-ascend-v0.32.0rc1-ernie55.patch  # Patch for vllm-ascend @ v0.32.0rc1 (24487f4f)
│   ├── hc_pre_ernie55_910b.patch             # 910B CANN hc_pre kernel Sqrt/Adds fix
│   └── apply_patches.sh                      # One-step patch & overlay installer
├── scripts/
│   ├── serve.sh                              # Multi-mode launcher (fast-dspark / fast-graph / ...)
│   ├── rebuild_hc_pre.sh                     # Isolated 910B hc_pre custom OPP builder
│   ├── install_overlay.py                    # Stages custom_transformer vendor overlay
│   ├── dspark_online.py                      # Online correctness, acceptance & perf suite
│   └── throughput.py                         # Concurrency throughput benchmark (c=1..128)
├── quant/
│   ├── run_quant.sh                          # 8-NPU parallel quantization launcher
│   ├── quant_ernie55.py                      # MXFP4->W4A8 & FP8->W8A8 converter
│   ├── verify_ernie_quant.py                 # Quantized checkpoint integrity checker
│   └── quant_report.json                     # Reference quantization report
├── recipe/
│   ├── config.json                           # Quantized model config reference
│   └── generation_config.json                # Sampling parameters reference
└── docs/
    ├── DSPARK.md
    ├── THROUGHPUT.md
    └── DEEPSEEK_COMPARISON.md
```

---

## Quick Start on `quay.io/ascend/vllm-ascend:v0.32.0rc1`

### 1. Start the Base Container

```bash
docker run -d --name ernie-serve --net=host --ipc=host --privileged \
  -v /data:/data \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro \
  quay.io/ascend/vllm-ascend:v0.32.0rc1 sleep infinity
```

*(Optionally quantize the base BF16/FP8/MXFP4 weights first using `quant/run_quant.sh` if you don't already have the W4A8 Ascend checkpoint.)*

### 2. Apply Patches & Build the 910B `hc_pre` Overlay

Copy this repository into the container (e.g. `/data/ernie55-repo`) and run:

```bash
docker exec -it ernie-serve bash -lc '
  cd /data/ernie55-repo
  bash patches/apply_patches.sh
'
```

`apply_patches.sh` performs:
1. Applies `patches/vllm-v0.32.0-ernie55.patch` to `/vllm-workspace/vllm` (`v0.32.0`).
2. Applies `patches/vllm-ascend-v0.32.0rc1-ernie55.patch` to `/vllm-workspace/vllm-ascend` (`v0.32.0rc1`).
3. Copies `scripts/*` and `patches/hc_pre_ernie55_910b.patch` into `/vllm-workspace/vllm-ascend/runtime/ernie55/`.
4. Builds the isolated `hc_pre` CANN kernel overlay at `/vllm-workspace/vllm-ascend/runtime/ernie55/opp/vendors/custom_transformer` (set `SKIP_HC_PRE_BUILD=1` to skip if already staged).

Verify unit tests:

```bash
docker exec -it ernie-serve bash -lc '
  cd /vllm-workspace/vllm-ascend
  pytest -W ignore -q tests/ut/models/test_ernie55_*.py
'
```

### 3. Serve ERNIE-5.5 W4A8 + DSpark

**Default 32K Context (max throughput, `max_num_seqs=128`, `width=4`):**

```bash
docker exec -d ernie-serve bash -lc '
  export ERNIE55_MODEL_DIR=/data/models/ERNIE-5.5-Flash-Preview-w4a8-Ascend
  bash /vllm-workspace/vllm-ascend/runtime/ernie55/serve.sh fast-dspark
'
```

**1M Context (`max_model_len=1048576`, `max_num_seqs=32`, `width=4`):**

```bash
docker exec -d ernie-serve bash -lc '
  export ERNIE55_MODEL_DIR=/data/models/ERNIE-5.5-Flash-Preview-w4a8-Ascend
  export ERNIE55_MAX_MODEL_LEN=1048576
  export ERNIE55_MAX_NUM_SEQS=32
  bash /vllm-workspace/vllm-ascend/runtime/ernie55/serve.sh fast-dspark
'
```

### 4. Verify & Benchmark

```bash
docker exec -it ernie-serve bash -lc '
  python3 /vllm-workspace/vllm-ascend/runtime/ernie55/dspark_online.py --port 8100 --expect-spec --perf
  python3 /vllm-workspace/vllm-ascend/runtime/ernie55/throughput.py --port 8100 --concurrency 1 8 32 --output-len 96 --trials 2
'
```

OpenAI-compatible endpoint: `http://<host>:8100/v1/chat/completions` (`model: "ernie55"`).

---

## Notes on Patch Porting (`main` → `v0.32.0rc1`)

- `vllm` `v0.32.0` (`5df63a72`) places `may_override_num_blocks` in `vllm.v1.core.kv_cache_utils` (instead of `kv_cache_planning` on `main`); `ernie5_5/cache_config.py` handles both transparently.
- `vllm-ascend` `v0.32.0rc1` (`24487f4f`) uses `_resolve_triton_ascend_op("sort")` directly in `ernie5_5/dsa_merge.py` when `sparse_index_remap._sort` is absent.
- `vllm` `v0.32.0` `minimax_m2` parser does not yet use `arg_value_extender`; `ernie5_5/parser.py` automatically detects this and enables `_ernie5_arg_value_extender` only when `arg_value_extender` is present.
