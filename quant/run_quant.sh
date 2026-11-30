#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
SRC=${SRC:-/data/models/ERNIE-5.5-Flash-Preview}
DST=${DST:-/data/models/ERNIE-5.5-Flash-Preview-w4a8-Ascend}
MSM_DIR=${MSM_DIR:-/data/ernie55_quant/msmodelslim}
WORLD_SIZE=${WORLD_SIZE:-8}

export SRC DST
export PYTHONPATH="${MSM_DIR}${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p "$DST"
rm -rf "${DST:?}/"*

pids=()
for r in $(seq 0 $((WORLD_SIZE - 1))); do
  python3 "$SCRIPT_DIR/quant_ernie55.py" --mode worker --rank "$r" --world-size "$WORLD_SIZE" \
    --src "$SRC" --dst "$DST" > "$SCRIPT_DIR/worker_${r}.log" 2>&1 &
  pids+=($!)
done

fail=0
for p in "${pids[@]}"; do
  if ! wait "$p"; then fail=1; fi
done
if [ "$fail" -ne 0 ]; then
  echo "WORKER FAILED (see $SCRIPT_DIR/worker_*.log)" >&2
  exit 1
fi

python3 "$SCRIPT_DIR/quant_ernie55.py" --mode merge --world-size "$WORLD_SIZE" --src "$SRC" --dst "$DST"
