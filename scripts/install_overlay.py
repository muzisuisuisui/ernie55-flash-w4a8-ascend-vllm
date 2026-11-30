#!/usr/bin/env python3
"""Populate an isolated CANN vendor tree with the rebuilt 910B HcPre kernels."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

p = argparse.ArgumentParser()
p.add_argument('build_kernel_dir', type=Path)
p.add_argument('stock_vendor', type=Path)
p.add_argument('output_vendor', type=Path)
a = p.parse_args()
relative = Path('op_impl/ai_core/tbe/kernel/ascend910b/hc_pre')
stock = a.stock_vendor / relative
built = {x.name: x for x in a.build_kernel_dir.iterdir() if x.suffix in ('.o', '.json')}
stock_files = {x.name for x in stock.iterdir() if x.suffix in ('.o', '.json')}
assert stock_files and built.keys() == stock_files, (sorted(stock_files), sorted(built))
assert not a.output_vendor.exists(), f'{a.output_vendor} already exists'
a.output_vendor.parent.mkdir(parents=True, exist_ok=True)
with tempfile.TemporaryDirectory(dir=a.output_vendor.parent) as temp:
    vendor = Path(temp) / 'custom_transformer'
    shutil.copytree(a.stock_vendor, vendor)
    digest = {}
    for name, src in sorted(built.items()):
        if src.suffix == '.o':
            assert src.read_bytes() != (stock / name).read_bytes(), name
        out = vendor / relative / name
        shutil.copyfile(src, out)
        digest[name] = hashlib.sha256(out.read_bytes()).hexdigest()
    (vendor / 'ernie55-hc-pre.manifest').write_text(json.dumps(digest, indent=2) + '\n')
    vendor.rename(a.output_vendor)
print(f'Staged HcPre overlay: {a.output_vendor}')
