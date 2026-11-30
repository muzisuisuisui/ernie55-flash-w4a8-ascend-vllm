#!/usr/bin/env bash
# Serve the ERNIE-5.5 W4A8 Ascend model on a dedicated eight-device host.
set -eo pipefail
requested_mode=${1:-fast-graph}
mode=$requested_mode
if [[ $requested_mode == fast-dspark ]]; then mode=fast-graph; fi
base=/vllm-workspace/vllm-ascend
runtime="$base/runtime/ernie55"
model=${ERNIE55_MODEL_DIR:-/data/models/ERNIE-5.5-Flash-Preview-w4a8-Ascend}
source /usr/local/Ascend/cann/set_env.sh
orig="$base/vllm_ascend/_cann_ops_custom/vendors/custom_transformer"
overlay="$runtime/opp/vendors/custom_transformer"
default_seqs=32
if [[ "$mode" == fast-graph && ${ERNIE55_MAX_MODEL_LEN:-32768} -le 32768 ]]; then default_seqs=128; fi
max_seqs=${ERNIE55_MAX_NUM_SEQS:-$default_seqs}
max_batched=${ERNIE55_MAX_NUM_BATCHED_TOKENS:-4096}
tp=${ERNIE55_TP_SIZE:-8}
dp=${ERNIE55_DP_SIZE:-1}
if [[ -z ${ERNIE55_CAPTURE_SIZES:-} ]]; then
  case "$max_seqs" in
    32) sizes='1,2,4,8,16,32' ;;
    64) sizes='1,2,4,8,16,24,32,48,64' ;;
    128) sizes='1,2,4,8,16,24,32,48,64,80,96,112,128' ;;
    *) echo 'Set ERNIE55_CAPTURE_SIZES explicitly for this max sequence count' >&2; exit 2 ;;
  esac
else
  sizes=$ERNIE55_CAPTURE_SIZES
fi
width=${ERNIE55_DSPARK_WIDTH:-4}
if [[ $requested_mode == fast-dspark ]]; then
  [[ $tp == 8 && $dp == 1 ]] || { echo 'fast-dspark requires TP8 and DP1' >&2; exit 2; }
  [[ $max_batched == 4096 ]] || {
    echo 'fast-dspark requires max_batched=4096' >&2; exit 2;
  }
  [[ ${ERNIE55_C128_PAGE_SIZE:-32} == 32 && ${ERNIE55_DSA_FUSED_MERGE:-true} == true ]] || {
    echo 'fast-dspark requires C128 page size 32 and fused DSA; use fast-graph for fallback' >&2; exit 2;
  }
  [[ -z ${ERNIE55_CAPTURE_SIZES:-} ]] || { echo 'fast-dspark uses fixed verified graph sizes' >&2; exit 2; }
  sizes=$(python3 - "$sizes" "$width" <<'PY_CAPTURE'
import sys
reqs = [int(s) for s in sys.argv[1].split(',')]
w = int(sys.argv[2])
print(','.join(map(str, sorted({n * q for n in reqs for q in (1, w, w + 1)}))))
PY_CAPTURE
)
fi
case "$mode" in
  fast-graph|fast-eager)
    test -s "$overlay/ernie55-hc-pre.manifest"
    export ASCEND_CUSTOM_OPP_PATH="$overlay:$orig${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
    export LD_LIBRARY_PATH="$orig/op_api/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    page=${ERNIE55_C128_PAGE_SIZE:-32}
    case "$page" in 32|64|128) ;; *) echo "Invalid C128 page size: $page" >&2; exit 2 ;; esac
    default_merge=false
    if [[ "$mode" == fast-graph ]]; then default_merge=true; fi
    merge=${ERNIE55_DSA_FUSED_MERGE:-$default_merge}
    case "$merge" in true|false) ;; *) echo "Invalid ERNIE55_DSA_FUSED_MERGE: $merge" >&2; exit 2 ;; esac
    args=(--hf-overrides "{\"ernie_c128_page_size\":$page,\"ernie_dsa_fused_merge\":$merge}")
    ;;
  reference-graph|reference-eager)
    args=(--hf-overrides '{"ernie_mhc_impl":"reference"}')
    ;;
  native-graph|native-eager)
    args=()
    ;;
  *) echo "Unexpected mode: $mode" >&2; exit 2 ;;
esac
if [[ "$mode" == *-graph ]]; then
  default_compile_mode=0
  if [[ $requested_mode == fast-dspark ]]; then default_compile_mode=3; fi
  compile_mode=${ERNIE55_COMPILE_MODE:-$default_compile_mode}
  cg_mode=${ERNIE55_CUDAGRAPH_MODE:-FULL_DECODE_ONLY}
  args+=(--compilation-config "{\"mode\":$compile_mode,\"cudagraph_mode\":\"$cg_mode\",\"cudagraph_capture_sizes\":[$sizes]}" --cudagraph-metrics)
else
  args+=(--enforce-eager)
fi
export VLLM_ASCEND_ENABLE_NZ=2 HCCL_BUFFSIZE=1024 OMP_NUM_THREADS=4
additional_config=${ERNIE55_ADDITIONAL_CONFIG-}
if [[ -z ${ERNIE55_ADDITIONAL_CONFIG+x} && $requested_mode == fast-dspark ]]; then
  additional_config='{"enable_cpu_binding":true,"ascend_compilation_config":{"fuse_norm_quant":false,"enable_npugraph_ex":true,"enable_static_kernel":false,"enable_super_kernel":false}}'
fi
if [[ -n $additional_config ]]; then
  args+=(--additional-config "$additional_config")
fi
if [[ $requested_mode == fast-dspark ]]; then
  export VLLM_USE_V2_MODEL_RUNNER=1
  args+=(--speculative-config "{\"method\":\"dspark\",\"num_speculative_tokens\":$width}")
fi
mkdir -p "$runtime/logs"
cd "$base"
exec vllm serve "$model" --served-model-name ernie55 \
  --quantization ascend --tensor-parallel-size "$tp" --data-parallel-size "$dp" --enable-expert-parallel \
  --max-model-len "${ERNIE55_MAX_MODEL_LEN:-32768}" --max-num-batched-tokens "$max_batched" \
  --max-num-seqs "$max_seqs" --gpu-memory-utilization 0.90 --trust-remote-code \
  --tokenizer-mode ernie5_5 --reasoning-parser ernie5 \
  --enable-auto-tool-choice --tool-call-parser ernie5 \
  --port "${ERNIE55_PORT:-8100}" --host "${ERNIE55_HOST:-0.0.0.0}" \
  "${args[@]}" >>"${ERNIE55_LOG_FILE:-$runtime/logs/$requested_mode.log}" 2>&1
