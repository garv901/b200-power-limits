"""Per-sub-stage timing of V4Attention on one GPU (CUDA events at the mark points), plus the zero-input
live-indexer demo.  python bench.py LAYER [--tp 8] [--seconds 2] [--nprompts 1]

data modes: real (real weights, RMS-normalised random x * attn_norm), urand (random weights with the real
weights' scales, same x), zero (zero weights, zero x). The indexer choice made on 'real' is replayed in all
three modes (zero-data rule), so the attention reads the same positions in every mode.
TP: rank 0 of tp_size, processing nprompts x 16384 tokens (the TP rank sees all prompts).
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v4attn import (COMPRESS_RATIOS, DIM, HEAD_DIM, IDX_HEAD_DIM, IDX_HEADS, IDX_TOPK, N_HEADS, O_GROUPS,  # noqa
                    O_LORA, Q_LORA, ROPE_DIM, WINDOW, V4Attention, load_attn_weights, _find_index)


def flops(T_list, ratio, tp, kernel_heads):
    """Matmul FLOPs (2*M*N*K) per sub-stage for one rank."""
    T = sum(T_list)
    H = N_HEADS // tp
    G = O_GROUPS // tp
    f1 = 2 * T * DIM * (Q_LORA + HEAD_DIM) + 2 * T * Q_LORA * H * HEAD_DIM
    coff = 2 if ratio == 4 else 1
    f2 = 2 * T * DIM * 2 * coff * HEAD_DIM  # compressor wkv_gate
    if ratio == 4:
        f2 += 2 * T * Q_LORA * IDX_HEADS * IDX_HEAD_DIM + 2 * T * DIM * IDX_HEADS + 2 * T * DIM * 2 * 2 * IDX_HEAD_DIM
        # indexer logits: each query scores the compressed tokens before it (rows with <= 1024 candidates skip)
        for L in T_list:
            n = torch.arange(L, dtype=torch.float64)
            c = ((n + 1) // 4)
            c = torch.where(c > IDX_TOPK, c, torch.zeros_like(c))
            f2 += float(2 * IDX_HEADS * IDX_HEAD_DIM * c.sum())
    # sparse attention: per query, keys = window (<=128) + compressed (<=1024 for c4, pos/128 for c128)
    keys = 0.0
    for L in T_list:
        n = torch.arange(L, dtype=torch.float64)
        k = torch.clamp(n + 1, max=WINDOW)
        k = k + (torch.clamp((n + 1) // 4, max=IDX_TOPK) if ratio == 4 else (n + 1) // 128)
        keys += float(k.sum())
    f3_useful = 2 * 2 * keys * H * HEAD_DIM  # QK^T (d=512) + PV (d_v=512)
    f3_kernel = 2 * 2 * keys * kernel_heads * HEAD_DIM
    f4 = 2 * T * G * O_LORA * (N_HEADS * HEAD_DIM // O_GROUPS) + 2 * T * G * O_LORA * DIM
    return {"1_qkv_proj": f1, "2_compress_index": f2, "3_attn_useful": f3_useful, "3_attn_kernel": f3_kernel,
            "4_o_proj": f4}


def make_x(T, layer, seed):
    from safetensors import safe_open
    idxf = _find_index(None)
    wmap = json.load(open(idxf))["weight_map"]
    with safe_open(os.path.join(os.path.dirname(idxf), wmap[f"layers.{layer}.attn_norm.weight"]), "pt") as f:
        w = f.get_tensor(f"layers.{layer}.attn_norm.weight").float().cuda()
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(T, DIM, device="cuda", generator=g)
    return (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * w).to(torch.bfloat16)


def time_mode(att, x, seq_lens, idx, seconds):
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
    sums = [0.0] * 4
    n = 0

    def mark(k):
        ev[k].record()

    for _ in range(2):  # warmup
        att.forward(x, seq_lens, idx_topk=idx, mark=mark)
    torch.cuda.synchronize()
    t_end = time.time() + seconds
    allev = []
    while time.time() < t_end:
        evs = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
        att.forward(x, seq_lens, idx_topk=idx, mark=lambda k, evs=evs: evs[k].record())
        allev.append(evs)
        n += 1
        if len(allev) > 8:
            allev[-8][4].synchronize()
    torch.cuda.synchronize()
    for evs in allev:
        for k in range(4):
            sums[k] += evs[k].elapsed_time(evs[k + 1])
    per = [s / n for s in sums]
    return {"iters": n, "ms": {"1_qkv_proj": per[0], "2_compress_index": per[1], "3_attn": per[2],
                               "4_o_proj": per[3], "total": sum(per)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("layer", type=int)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--nprompts", type=int, default=1)
    ap.add_argument("--seconds", type=float, default=2.0)
    ap.add_argument("--T", type=int, default=16384)
    a = ap.parse_args()
    layer, tp = a.layer, a.tp
    ratio = COMPRESS_RATIOS[layer]
    W = load_attn_weights(None, layer)
    seq_lens = [a.T] * a.nprompts
    x = torch.cat([make_x(a.T, layer, 100 + p) for p in range(a.nprompts)])
    res = {"layer": layer, "ratio": ratio, "tp": tp, "seq_lens": seq_lens, "gpu": torch.cuda.get_device_name()}
    att = V4Attention(layer, W, tp_rank=0, tp_size=tp, data="real")
    res["kernel_num_heads"] = att.kernel_num_heads
    res["flops"] = flops(seq_lens, ratio, tp, att.kernel_num_heads)
    idx = None
    if ratio == 4:
        att.forward(x, seq_lens)
        idx = att.last_idx_topk.clone()
        # zero-input demo: what the live indexer picks on zero data (no replay)
        zatt = V4Attention(layer, W, tp_rank=0, tp_size=tp, data="zero")
        xz = torch.zeros_like(x)
        zo = zatt.forward(xz, seq_lens)
        zidx = zatt.last_idx_topk.clone()
        r = a.T - 1
        rs = set(idx[r][idx[r] >= 0].tolist())
        zs = set(zidx[r][zidx[r] >= 0].tolist())
        rows = torch.arange(sum(seq_lens), device="cuda") % a.T
        choose = (rows + 1) // 4 > IDX_TOPK
        zsorted = zidx.sort(1)[0]
        res["zero_live_indexer"] = {
            "last_row_overlap_with_real": len(rs & zs) / len(rs),
            "last_row_zero_choice_head": sorted(zs)[:8], "last_row_zero_choice_tail": sorted(zs)[-8:],
            "last_row_real_choice_head": sorted(rs)[:8],
            "frac_choosing_rows_identical_to_real": float((zsorted == idx.sort(1)[0]).all(1)[choose].float().mean()),
            "zero_out_nan": bool(zo.isnan().any()),
        }
        del zatt
    del att
    torch.cuda.empty_cache()
    res["modes"] = {}
    for mode in ("real", "urand", "zero"):
        att = V4Attention(layer, W, tp_rank=0, tp_size=tp, data=mode)
        xm = torch.zeros_like(x) if mode == "zero" else x
        out = att.forward(xm, seq_lens, idx_topk=idx)
        r = time_mode(att, xm, seq_lens, idx, a.seconds)
        r["out_rms"] = out.float().pow(2).mean().sqrt().item()
        r["out_nan"] = bool(out.isnan().any())
        if idx is not None:
            r["live_idx_equals_replay_sets"] = float(
                (att.last_idx_topk.sort(1)[0] == idx.sort(1)[0]).all(1).float().mean())
        res["modes"][mode] = r
        del att
        torch.cuda.empty_cache()
    tf = {k: v / 1e12 for k, v in res["flops"].items()}
    res["tflops_per_s_real"] = {
        "1": tf["1_qkv_proj"] / res["modes"]["real"]["ms"]["1_qkv_proj"] * 1e3,
        "2": tf["2_compress_index"] / res["modes"]["real"]["ms"]["2_compress_index"] * 1e3,
        "3_kernel": tf["3_attn_kernel"] / res["modes"]["real"]["ms"]["3_attn"] * 1e3,
        "4": tf["4_o_proj"] / res["modes"]["real"]["ms"]["4_o_proj"] * 1e3,
    }
    print("RESULT", json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
