"""Fused SwiGLU + per-token 1x128 FP8 cast (UE8M0 scales), as one Triton kernel.

Production engines fuse this step (for example SGLang's silu_and_mul + per-token-group quant).
The unfused torch version takes about 40 % of a V4-Pro expert layer and would add a light gap
between the two expert GEMMs, so the harness uses this kernel.
Output matches deep_gemm.utils.per_token_cast_to_fp8(swiglu(h), use_ue8m0=True, gran_k=128).
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _swiglu_quant(h_ptr, q_ptr, s_ptr, inter, stride_h, stride_q, stride_s, G: tl.constexpr):
    row = tl.program_id(0)
    grp = tl.program_id(1)
    cols = grp * G + tl.arange(0, G)
    g = tl.load(h_ptr + row * stride_h + cols).to(tl.float32)
    u = tl.load(h_ptr + row * stride_h + inter + cols).to(tl.float32)
    a = g / (1.0 + tl.exp(-g))
    # torch computes silu(g) and the product in bf16; round the same way
    a = a.to(tl.bfloat16).to(tl.float32)
    y = (a * u).to(tl.bfloat16).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(y), axis=0), 1e-4)
    sf = amax / 448.0
    # ceil to a power of two (UE8M0)
    bits = sf.to(tl.int32, bitcast=True)
    exp = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
    exp = tl.minimum(tl.maximum(exp, 1), 254)
    sf = (exp << 23).to(tl.float32, bitcast=True)
    tl.store(q_ptr + row * stride_q + cols, (y * (1.0 / sf)).to(tl.float8e4nv))
    tl.store(s_ptr + row * stride_s + grp, sf)


def swiglu_quant(h):
    """h: (m, 2*inter) bf16 -> (fp8 (m, inter), sf float (m, inter/128))."""
    m, n2 = h.shape
    inter = n2 // 2
    assert inter % 128 == 0 and h.is_contiguous()
    q = torch.empty((m, inter), dtype=torch.float8_e4m3fn, device=h.device)
    s = torch.empty((m, inter // 128), dtype=torch.float, device=h.device)
    if m:
        _swiglu_quant[(m, inter // 128)](h, q, s, inter, h.stride(0), q.stride(0), s.stride(0), G=128, num_warps=1)
    return q, s
