#!/usr/bin/env bash
set -euo pipefail

REPO_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
VLLM_DIR=${VLLM_DIR:-/vllm-workspace/vllm}
VLLM_ASCEND_DIR=${VLLM_ASCEND_DIR:-/vllm-workspace/vllm-ascend}
RUNTIME_DIR="$VLLM_ASCEND_DIR/runtime/ernie55"

echo "[1/4] Applying patch to vllm ($VLLM_DIR)..."
git -C "$VLLM_DIR" apply --check "$REPO_DIR/patches/vllm-v0.32.0-ernie55.patch"
git -C "$VLLM_DIR" apply "$REPO_DIR/patches/vllm-v0.32.0-ernie55.patch"

echo "[2/4] Applying patch to vllm-ascend ($VLLM_ASCEND_DIR)..."
git -C "$VLLM_ASCEND_DIR" apply --check "$REPO_DIR/patches/vllm-ascend-v0.32.0rc1-ernie55.patch"
git -C "$VLLM_ASCEND_DIR" apply "$REPO_DIR/patches/vllm-ascend-v0.32.0rc1-ernie55.patch"

echo "[3/4] Installing runtime scripts into $RUNTIME_DIR..."
mkdir -p "$RUNTIME_DIR"
cp "$REPO_DIR/patches/hc_pre_ernie55_910b.patch" "$RUNTIME_DIR/"
cp "$REPO_DIR/scripts/serve.sh" "$REPO_DIR/scripts/rebuild_hc_pre.sh" \
   "$REPO_DIR/scripts/install_overlay.py" "$REPO_DIR/scripts/dspark_online.py" \
   "$REPO_DIR/scripts/throughput.py" "$RUNTIME_DIR/"
chmod +x "$RUNTIME_DIR"/*.sh "$RUNTIME_DIR"/*.py

if [[ "${SKIP_HC_PRE_BUILD:-0}" != "1" ]]; then
  echo "[4/4] Building isolated 910B hc_pre CANN overlay..."
  git -C "$VLLM_ASCEND_DIR" add -A
  ERNIE55_CANN_SOURCE_REVISION=${ERNIE55_CANN_SOURCE_REVISION:-HEAD} bash "$RUNTIME_DIR/rebuild_hc_pre.sh"
else
  echo "[4/4] Skipping hc_pre overlay build (SKIP_HC_PRE_BUILD=1)."
fi

echo "Done! Run unit tests with:"
echo "  cd $VLLM_ASCEND_DIR && pytest -W ignore -q tests/ut/models/test_ernie55_*.py"
