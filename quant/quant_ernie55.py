#!/usr/bin/env python3
import argparse, collections, json, os, shutil, sys, time
import torch, torch_npu
from safetensors import safe_open
from safetensors.torch import save_file

from msmodelslim.ir.qal import QStorage, QDType
from msmodelslim.core.quantizer.impl.ssz import WeightPerChannelSsz
from msmodelslim.core.quantizer.impl.minmax import WeightPerChannelMinmax
from msmodelslim.core.quantizer.base import QConfig
from msmodelslim.core.quant_service.modelslim_v1.save.utils.pack import w4a8_pack_int4, process_scale

SRC = os.environ.get("SRC", "/data/models/ERNIE-5.5-Flash-Preview")
DST = os.environ.get("DST", "/data/models/ERNIE-5.5-Flash-Preview-w4a8-Ascend")
MAX_SHARD_BYTES = 4 * 1024 * 1024 * 1024  # 4 GiB per safetensors shard

def make_fp4_table(device):
    return torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
         0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32, device=device
    )

def decode_fp4(packed, scale_inv, fp4_table):
    u8 = packed.view(torch.uint8)
    low = u8 & 0x0F
    high = (u8 >> 4) & 0x0F
    idx = torch.stack([low, high], dim=-1).flatten(-2).long()
    vals = fp4_table[idx]
    raw_exp = scale_inv.view(torch.uint8).to(torch.int32) - 127
    scales = torch.ldexp(torch.ones_like(raw_exp, dtype=torch.float32), raw_exp)
    fp4_block = (packed.size(1) * 2) // scale_inv.size(1)
    scales = scales.repeat_interleave(fp4_block, dim=-1)
    return vals * scales

def decode_fp8(w_fp32, s):
    ob = 128 if (w_fp32.size(0) % s.size(0) != 0) else (w_fp32.size(0) // s.size(0))
    ib = 128 if (w_fp32.size(1) % s.size(1) != 0) else (w_fp32.size(1) // s.size(1))
    s_exp = s.float().repeat_interleave(ob, dim=0).repeat_interleave(ib, dim=1)
    return w_fp32 * s_exp[:w_fp32.size(0), :w_fp32.size(1)]

def run_worker(rank: int, world_size: int):
    device = f"npu:{rank}"
    torch.npu.set_device(rank)
    fp4_table = make_fp4_table(device)

    idx_data = json.load(open(f"{SRC}/model.safetensors.index.json"))
    weight_map = idx_data["weight_map"]
    shards = sorted(set(weight_map.values()))
    my_shards = [s for i, s in enumerate(shards) if i % world_size == rank]

    # Group keys by their weight shard
    shard_to_keys = collections.defaultdict(list)
    for k, sh in weight_map.items():
        if not k.endswith("_scale_inv"):
            shard_to_keys[sh].append(k)

    qcfg_w4 = QConfig(scope="per_channel", dtype="int4", symmetric=True, method="ssz")
    qcfg_w8 = QConfig(scope="per_channel", dtype="int8", symmetric=True, method="minmax")

    open_cache = {}
    def get_tensor_from_shard(sh_name, key, dev="cpu"):
        cache_key = (sh_name, dev)
        if cache_key not in open_cache:
            if len(open_cache) > 8:
                open_cache.clear()
            open_cache[cache_key] = safe_open(f"{SRC}/{sh_name}", framework="pt", device=dev)
        return open_cache[cache_key].get_tensor(key)

    out_tensors = {}
    out_bytes = 0
    part_idx = 0
    local_wmap = {}
    local_desc = {}
    stats = {
        "w4": {"count": 0, "cos_sum": 0.0, "cos_min": 1.0, "rel_sum": 0.0, "rel_max": 0.0},
        "w8": {"count": 0, "cos_sum": 0.0, "cos_min": 1.0, "rel_sum": 0.0, "rel_max": 0.0},
        "float": {"count": 0},
    }

    def flush():
        nonlocal out_tensors, out_bytes, part_idx
        if not out_tensors:
            return
        fname = f"part-r{rank}-{part_idx:04d}.safetensors"
        save_file(out_tensors, f"{DST}/{fname}")
        for tk in out_tensors:
            local_wmap[tk] = fname
        out_tensors = {}
        out_bytes = 0
        part_idx += 1

    def add_tensor(name, tensor, qtype):
        nonlocal out_bytes
        t_cpu = tensor.cpu().contiguous()
        out_tensors[name] = t_cpu
        local_desc[name] = qtype
        out_bytes += t_cpu.numel() * t_cpu.element_size()
        if out_bytes >= MAX_SHARD_BYTES:
            flush()

    t0 = time.time()
    for si, sh in enumerate(my_shards):
        keys = sorted(shard_to_keys[sh])
        for k in keys:
            sk = f"{k}_scale_inv"
            has_scale = sk in weight_map
            if ".experts." in k and k.endswith(".weight"):
                pw = get_tensor_from_shard(sh, k, dev=device)
                ps = get_tensor_from_shard(weight_map[sk], sk, dev=device)
                w_fp32 = decode_fp4(pw, ps, fp4_table)
                q = WeightPerChannelSsz(qcfg_w4)
                q.init_weight(QStorage(QDType.FLOAT, value=w_fp32))
                deq = q.forward(None).float()
                qw = q.get_q_storage().value
                ws = q.get_q_param().ext["scale"].float()

                cos = torch.nn.functional.cosine_similarity(w_fp32.flatten(), deq.flatten(), dim=0).item()
                rel = ((w_fp32 - deq).norm() / w_fp32.norm().clamp(min=1e-12)).item()
                s = stats["w4"]
                s["count"] += 1
                s["cos_sum"] += cos
                s["cos_min"] = min(s["cos_min"], cos)
                s["rel_sum"] += rel
                s["rel_max"] = max(s["rel_max"], rel)

                prefix = k[:-7]
                packed = w4a8_pack_int4(qw.cpu().to(torch.int8))
                sb = process_scale(prefix, (qw.float().T * ws).T, 16).to(torch.float32)
                ws_col = ws.reshape(-1, 1).to(torch.float32)
                wo_col = torch.zeros_like(ws_col)

                add_tensor(f"{prefix}.weight", packed, "W4A8_DYNAMIC")
                add_tensor(f"{prefix}.weight_scale", ws_col, "W4A8_DYNAMIC")
                add_tensor(f"{prefix}.weight_offset", wo_col, "W4A8_DYNAMIC")
                add_tensor(f"{prefix}.scale_bias", sb, "W4A8_DYNAMIC")
            elif k.endswith("linear_o_group_proj") and has_scale:
                pw = get_tensor_from_shard(sh, k, dev="cpu").float().to(device)
                ps = get_tensor_from_shard(weight_map[sk], sk, dev=device)
                w_bf16 = decode_fp8(pw, ps).to(torch.bfloat16)
                add_tensor(k, w_bf16, "FLOAT")
                stats["float"]["count"] += 1
            elif has_scale:
                pw = get_tensor_from_shard(sh, k, dev="cpu").float().to(device)
                ps = get_tensor_from_shard(weight_map[sk], sk, dev=device)
                w_fp32 = decode_fp8(pw, ps)
                q = WeightPerChannelMinmax(qcfg_w8)
                q.init_weight(QStorage(QDType.FLOAT, value=w_fp32))
                deq = q.forward(None).float()
                qw = q.get_q_storage().value
                ws = q.get_q_param().ext["scale"].float()

                cos = torch.nn.functional.cosine_similarity(w_fp32.flatten(), deq.flatten(), dim=0).item()
                rel = ((w_fp32 - deq).norm() / w_fp32.norm().clamp(min=1e-12)).item()
                s = stats["w8"]
                s["count"] += 1
                s["cos_sum"] += cos
                s["cos_min"] = min(s["cos_min"], cos)
                s["rel_sum"] += rel
                s["rel_max"] = max(s["rel_max"], rel)

                prefix = k[:-7] if k.endswith(".weight") else k
                ws_col = ws.reshape(-1, 1).to(torch.float32)
                wo_col = torch.zeros_like(ws_col)
                add_tensor(f"{prefix}.weight", qw.to(torch.int8), "W8A8_DYNAMIC")
                add_tensor(f"{prefix}.weight_scale", ws_col, "W8A8_DYNAMIC")
                add_tensor(f"{prefix}.weight_offset", wo_col, "W8A8_DYNAMIC")
            else:
                t = get_tensor_from_shard(sh, k, dev="cpu")
                add_tensor(k, t, "FLOAT")
                stats["float"]["count"] += 1

        if (si + 1) % 2 == 0 or (si + 1) == len(my_shards):
            el = time.time() - t0
            print(f"[rank {rank}] shard {si+1}/{len(my_shards)} ({sh}) elapsed={el:.1f}s w4={stats['w4']['count']} w8={stats['w8']['count']}", flush=True)

    flush()
    meta = {"wmap": local_wmap, "desc": local_desc, "stats": stats}
    json.dump(meta, open(f"{DST}/meta_r{rank}.json", "w"))
    print(f"[rank {rank}] DONE in {time.time()-t0:.1f}s", flush=True)

def merge(world_size: int):
    # Rename part-r*-*.safetensors cleanly to quant_model_weights-NNNNN-of-MMMMM.safetensors
    parts = sorted(f for f in os.listdir(DST) if f.startswith("part-r") and f.endswith(".safetensors"))
    total_parts = len(parts)
    rename_map = {}
    for i, p in enumerate(parts, 1):
        new_name = f"quant_model_weights-{i:05d}-of-{total_parts:05d}.safetensors"
        os.rename(f"{DST}/{p}", f"{DST}/{new_name}")
        rename_map[p] = new_name

    full_wmap = {}
    full_desc = {"model_quant_type": "W4A8_DYNAMIC", "group_size": 0, "version": "1.0.0"}
    agg = {
        "w4": {"count": 0, "cos_sum": 0.0, "cos_min": 1.0, "rel_sum": 0.0, "rel_max": 0.0},
        "w8": {"count": 0, "cos_sum": 0.0, "cos_min": 1.0, "rel_sum": 0.0, "rel_max": 0.0},
        "float": {"count": 0},
    }
    for r in range(world_size):
        m = json.load(open(f"{DST}/meta_r{r}.json"))
        for k, fn in m["wmap"].items():
            full_wmap[k] = rename_map[fn]
        full_desc.update(m["desc"])
        for t in ("w4", "w8"):
            agg[t]["count"] += m["stats"][t]["count"]
            agg[t]["cos_sum"] += m["stats"][t]["cos_sum"]
            agg[t]["cos_min"] = min(agg[t]["cos_min"], m["stats"][t]["cos_min"])
            agg[t]["rel_sum"] += m["stats"][t]["rel_sum"]
            agg[t]["rel_max"] = max(agg[t]["rel_max"], m["stats"][t]["rel_max"])
        agg["float"]["count"] += m["stats"]["float"]["count"]
        os.remove(f"{DST}/meta_r{r}.json")

    total_bytes = sum(os.path.getsize(f"{DST}/{fn}") for fn in set(full_wmap.values()))
    json.dump(
        {"metadata": {"total_size": total_bytes}, "weight_map": full_wmap},
        open(f"{DST}/quant_model_weights.safetensors.index.json", "w"),
        indent=2,
    )
    json.dump(full_desc, open(f"{DST}/quant_model_description.json", "w"), indent=2)

    cfg = json.load(open(f"{SRC}/config.json"))
    cfg["quantization_config"] = {"quant_method": "ascend", "model_quant_type": "W4A8_DYNAMIC"}
    json.dump(cfg, open(f"{DST}/config.json", "w"), indent=2, ensure_ascii=False)

    for fn in os.listdir(SRC):
        if fn.endswith(".safetensors") or fn in ("model.safetensors.index.json", "config.json"):
            continue
        sp = f"{SRC}/{fn}"
        if os.path.isfile(sp):
            shutil.copy2(sp, f"{DST}/{fn}")

    report = {
        "total_shards": total_parts,
        "total_size_gb": round(total_bytes / (1024**3), 2),
        "total_tensors": len(full_wmap),
        "w4_matrices": agg["w4"]["count"],
        "w4_mean_cos": agg["w4"]["cos_sum"] / max(1, agg["w4"]["count"]),
        "w4_min_cos": agg["w4"]["cos_min"],
        "w4_mean_rel_err": agg["w4"]["rel_sum"] / max(1, agg["w4"]["count"]),
        "w4_max_rel_err": agg["w4"]["rel_max"],
        "w8_matrices": agg["w8"]["count"],
        "w8_mean_cos": agg["w8"]["cos_sum"] / max(1, agg["w8"]["count"]),
        "w8_min_cos": agg["w8"]["cos_min"],
        "w8_mean_rel_err": agg["w8"]["rel_sum"] / max(1, agg["w8"]["count"]),
        "w8_max_rel_err": agg["w8"]["rel_max"],
        "float_tensors": agg["float"]["count"],
    }
    json.dump(report, open(f"{DST}/quant_report.json", "w"), indent=2)
    print("=== MERGE COMPLETE ===", json.dumps(report, indent=2))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["worker", "merge"], required=True)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world-size", type=int, default=8)
    ap.add_argument("--src", default=None, help="Source model directory (overrides SRC env)")
    ap.add_argument("--dst", default=None, help="Output quantized directory (overrides DST env)")
    args = ap.parse_args()
    if args.src:
        SRC = args.src
    if args.dst:
        DST = args.dst
    os.makedirs(DST, exist_ok=True)
    if args.mode == "worker":
        run_worker(args.rank, args.world_size)
    else:
        merge(args.world_size)
