"""Triton kernels for the separate shared expert (1x128 UE8M0 FP8 activations, as DeepGEMM fp8_gemm_nt wants):
cast_fp8(x) and swiglu_clamp_fp8(h, limit) (SwiGLU with V4's clamp: gate <= limit, |up| <= limit)."""
import torch
import triton
import triton.language as tl


@triton.jit
def _ue8m0(amax):
    sf = tl.maximum(amax, 1e-4) / 448.0
    bits = sf.to(tl.int32, bitcast=True)
    exp = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
    exp = tl.minimum(tl.maximum(exp, 1), 254)
    return (exp << 23).to(tl.float32, bitcast=True)


@triton.jit
def _cast(x_ptr, q_ptr, s_ptr, sx, sq, ss, G: tl.constexpr):
    r, g = tl.program_id(0), tl.program_id(1)
    c = g * G + tl.arange(0, G)
    y = tl.load(x_ptr + r * sx + c).to(tl.float32)
    sf = _ue8m0(tl.max(tl.abs(y), axis=0))
    tl.store(q_ptr + r * sq + c, (y / sf).to(tl.float8e4nv))
    tl.store(s_ptr + r * ss + g, sf)


@triton.jit
def _swiglu(h_ptr, q_ptr, s_ptr, inter, sh, sq, ss, limit, G: tl.constexpr):
    r, g = tl.program_id(0), tl.program_id(1)
    c = g * G + tl.arange(0, G)
    a = tl.minimum(tl.load(h_ptr + r * sh + c).to(tl.float32), limit)
    u = tl.minimum(tl.maximum(tl.load(h_ptr + r * sh + inter + c).to(tl.float32), -limit), limit)
    y = a / (1.0 + tl.exp(-a)) * u
    sf = _ue8m0(tl.max(tl.abs(y), axis=0))
    tl.store(q_ptr + r * sq + c, (y / sf).to(tl.float8e4nv))
    tl.store(s_ptr + r * ss + g, sf)


def cast_fp8(x):
    m, n = x.shape
    q = torch.empty(m, n, dtype=torch.float8_e4m3fn, device=x.device)
    s = torch.empty(m, n // 128, dtype=torch.float32, device=x.device)
    if m:
        _cast[(m, n // 128)](x, q, s, x.stride(0), q.stride(0), s.stride(0), G=128, num_warps=1)
    return q, s


def swiglu_clamp_fp8(h, limit):
    m, n2 = h.shape
    inter = n2 // 2
    q = torch.empty(m, inter, dtype=torch.float8_e4m3fn, device=h.device)
    s = torch.empty(m, inter // 128, dtype=torch.float32, device=h.device)
    if m:
        _swiglu[(m, inter // 128)](h, q, s, inter, h.stride(0), q.stride(0), s.stride(0), limit, G=128, num_warps=1)
    return q, s
