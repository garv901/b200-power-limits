"""Smoke (1 GPU): the fused Triton SwiGLU + FP8 cast matches the torch reference, and its speed."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'harness'))
import torch
from deep_gemm.utils import per_token_cast_to_fp8
from act_quant import swiglu_quant
from experts import swiglu

for m, inter in [(98304, 3072), (163840, 512), (1000, 2048)]:
    h = torch.randn(m, 2 * inter, dtype=torch.bfloat16, device='cuda')
    q, s = swiglu_quant(h)
    rq, rs = per_token_cast_to_fp8(swiglu(h), use_ue8m0=True, gran_k=128)
    sf_eq = torch.equal(s, rs)
    deq = q.float().view(m, -1, 128) * s.unsqueeze(2); rdeq = rq.float().view(m, -1, 128) * rs.unsqueeze(2)
    mism = (q.view(torch.uint8) != rq.view(torch.uint8)).float().mean().item()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(3): swiglu_quant(h)
    a.record()
    for _ in range(20): swiglu_quant(h)
    b.record(); torch.cuda.synchronize()
    t = a.elapsed_time(b) / 20
    a.record()
    for _ in range(5): per_token_cast_to_fp8(swiglu(h), use_ue8m0=True, gran_k=128)
    b.record(); torch.cuda.synchronize()
    t_ref = a.elapsed_time(b) / 5
    gbs = (h.numel() * 2 + q.numel()) / t / 1e6
    print(f'm={m} inter={inter} scales_equal={sf_eq} fp8_byte_mismatch={mism:.2e} max_abs_dequant_diff={(deq - rdeq).abs().max().item():.3e} '
          f'fused {t:.3f} ms ({gbs:.0f} GB/s) torch {t_ref:.3f} ms', flush=True)
