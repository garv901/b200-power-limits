"""Triton kernels for the TP MoE path: permute (scatter token rows to their expert rows) and unpermute
(weighted sum of the top-k expert outputs of each token). Production TP MoE engines use fused kernels of the
same kind (e.g. SGLang ep_scatter / ep_gather for the DeepGEMM path); torch index ops were ~10x slower here.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _scatter_rows(x_ptr, xs_ptr, src_ptr, dst_ptr, out_ptr, outs_ptr,
                  W: tl.constexpr, WS: tl.constexpr, BW: tl.constexpr, BS: tl.constexpr):
    i = tl.program_id(0)
    s = tl.load(src_ptr + i).to(tl.int64)
    d = tl.load(dst_ptr + i).to(tl.int64)
    for c in tl.range(0, W, BW):
        o = c + tl.arange(0, BW)
        m = o < W
        tl.store(out_ptr + d * W + o, tl.load(x_ptr + s * W + o, mask=m), mask=m)
    o = tl.arange(0, BS)
    m = o < WS
    tl.store(outs_ptr + d * WS + o, tl.load(xs_ptr + s * WS + o, mask=m), mask=m)


def scatter_rows(x_fp8, x_sf, src, dst, out_u8, out_sf):
    """out[dst[i]] = x[src[i]] for the FP8 rows (copied as int64 words) and their float scales."""
    x64 = x_fp8.view(torch.uint8).view(torch.int64)
    o64 = out_u8.view(torch.int64)
    W, WS = x64.shape[1], x_sf.shape[1]
    _scatter_rows[(src.numel(),)](x64, x_sf, src, dst, o64, out_sf, W=W, WS=WS, BW=1024,
                                  BS=triton.next_power_of_2(WS), num_warps=4)


@triton.jit
def _gather_sum(y_ptr, dest_ptr, w_ptr, out_ptr, H: tl.constexpr, K: tl.constexpr, BH: tl.constexpr):
    t = tl.program_id(0)
    o = tl.program_id(1) * BH + tl.arange(0, BH)
    m = o < H
    acc = tl.zeros((BH,), dtype=tl.float32)
    for j in tl.static_range(K):
        r = tl.load(dest_ptr + t * K + j).to(tl.int64)
        w = tl.load(w_ptr + t * K + j).to(tl.float32)
        acc += w * tl.load(y_ptr + r * H + o, mask=m).to(tl.float32)
    tl.store(out_ptr + t.to(tl.int64) * H + o, acc.to(tl.bfloat16), mask=m)


def gather_sum(y, dest, w, out):
    """out[t] = sum_j w[t, j] * y[dest[t, j]]; y (m, H) bf16, dest (T, K) int64, w (T, K)."""
    T, K = dest.shape
    H = y.shape[1]
    BH = 1024
    _gather_sum[(T, triton.cdiv(H, BH))](y, dest, w, out, H=H, K=K, BH=BH, num_warps=4)
    return out
