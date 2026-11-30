#!/usr/bin/env bash
# Build only the two HcPre kernel variants used by 910B. Never overwrite the stock vendor.
set -eo pipefail
runtime=$(cd -- "$(dirname -- "$0")" && pwd)
base=$(git -C "$runtime" rev-parse --show-toplevel)
source /usr/local/Ascend/cann/set_env.sh
revision=${ERNIE55_CANN_SOURCE_REVISION:-HEAD}
work=$(mktemp -d "${TMPDIR:-/tmp}/ernie55-hc-pre.XXXXXXXX")
printf 'Build directory: %s\n' "$work"
git -C "$base" archive "$revision" csrc | tar -x -C "$work"
cd "$work"
patch --batch -p1 < "$runtime/hc_pre_ernie55_910b.patch"
cd csrc
# Reuse the source checkout's third-party artifacts when available (offline build).
if [[ -d "$base/csrc/third_party" ]]; then
    cp -an "$base/csrc/third_party/." third_party/
fi
cached="$base/csrc/build/prepare_build/_deps/makeself-subbuild/makeself-populate-prefix/src/makeself-release-2.5.0-patch1.tar.gz"
if [[ -f "$cached" ]]; then
    python - "$cached" <<'PY'
import hashlib
from pathlib import Path
import re
import sys
archive = Path(sys.argv[1])
assert hashlib.sha256(archive.read_bytes()).hexdigest() == 'bfa730a5763cdb267904a130e02b2e48e464986909c0733ff1c96495f620369a'
p = Path('cmake/third_party/makeself-fetch.cmake')
text, n = re.subn(r'https://gitcode.com/[^" ]+\.tar\.gz', archive.as_uri(), p.read_text())
assert n == 1
p.write_text(text)
PY
fi
bash build.sh --opkernel --soc=ascend910b --ops=hc_pre --vendor_name=custom -j"${ERNIE55_BUILD_JOBS:-8}"
stock="$base/vllm_ascend/_cann_ops_custom/vendors/custom_transformer"
output=${1:-"$runtime/opp/vendors/custom_transformer"}
python "$runtime/install_overlay.py" "$work/csrc/build/binary/ascend910b/bin/hc_pre" "$stock" "$output"
