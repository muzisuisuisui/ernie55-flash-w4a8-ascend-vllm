import collections, json, os, torch
from safetensors import safe_open

import argparse
_ap = argparse.ArgumentParser()
_ap.add_argument("--model-dir", default=os.environ.get("MODEL_DIR", "/data/models/ERNIE-5.5-Flash-Preview-w4a8-Ascend"))
d = _ap.parse_args().model_dir
cfg = json.load(open(f"{d}/config.json"))
desc = json.load(open(f"{d}/quant_model_description.json"))
idx = json.load(open(f"{d}/quant_model_weights.safetensors.index.json"))
wm = idx["weight_map"]
labels = collections.Counter(v for k, v in desc.items() if k not in ("model_quant_type", "group_size", "version"))
print("quantization_config:", cfg.get("quantization_config"))
print("desc meta:", {k: desc[k] for k in ("model_quant_type", "group_size", "version")})
print("desc labels:", dict(labels), "sum=", sum(labels.values()))
print("index tensors:", len(wm), "shards:", len(set(wm.values())))
assert len(wm) == sum(labels.values()), "index vs desc mismatch!"

probes = [
    "model.layers.0.mlp.gate_proj.weight",
    "model.layers.0.mlp.gate_proj.weight_scale",
    "model.layers.0.self_attn.linear_o_group_proj",
    "model.layers.0.self_attn.gate_proj.weight",
    "model.layers.1.block_sparse_moe.experts.0.w1.weight",
    "model.layers.1.block_sparse_moe.experts.0.w1.weight_scale",
    "model.layers.1.block_sparse_moe.experts.0.w1.scale_bias",
    "model.layers.1.block_sparse_moe.experts.0.w2.weight",
    "model.layers.1.block_sparse_moe.experts.0.w2.scale_bias",
    "model.layers.1.block_sparse_moe.fc1_latent_proj.weight",
    "model.layers.1.block_sparse_moe.shared_experts.w1.weight",
    "model.layers.7.self_attn.kv_a_proj_with_mqa.weight",
    "model.layers.7.self_attn.kv_a_proj_with_mqa.weight_scale",
    "model.layers.7.self_attn.core_attention.indexer.wq_b.weight",
    "model.mtp.0.block_sparse_moe.experts.0.w1.weight",
    "model.mtp.0.block_sparse_moe.experts.0.w1.scale_bias",
    "model.embed_tokens.weight",
    "lm_head.weight",
]
for k in probes:
    sh = wm[k]
    with safe_open(f"{d}/{sh}", framework="pt", device="cpu") as f:
        t = f.get_tensor(k)
        has_nan = torch.isnan(t.float()).any().item() if t.is_floating_point() else False
        print(f"  {k:58s} {desc[k]:13s} {str(t.dtype):14s} {str(tuple(t.shape)):16s} nan={has_nan}")
