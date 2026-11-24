"""Smoke 2 (1 GPU): FlashInfer causal prefill attention on long prompts (the attention block of the harness).
usage: python smoke_flashinfer.py <out.json>"""
import json, sys
import torch, flashinfer

res = {}
for (seq, hq, hkv, d) in [(16384, 64, 8, 128), (16384, 16, 2, 256), (4096, 64, 8, 128)]:
    q = torch.randn(seq, hq, d, dtype=torch.bfloat16, device='cuda')
    k = torch.randn(seq, hkv, d, dtype=torch.bfloat16, device='cuda')
    v = torch.randn(seq, hkv, d, dtype=torch.bfloat16, device='cuda')
    o = flashinfer.single_prefill_with_kv_cache(q, k, v, causal=True)
    # check a few rows against torch SDPA
    rows = torch.tensor([0, seq // 2, seq - 1], device='cuda')
    kk = k.repeat_interleave(hq // hkv, dim=1).float(); vv = v.repeat_interleave(hq // hkv, dim=1).float()
    err = 0.0
    for r in rows.tolist():
        s = torch.einsum('hd,khd->hk', q[r].float(), kk[:r + 1]) / d ** 0.5
        ref = torch.einsum('hk,khd->hd', s.softmax(-1), vv[:r + 1])
        err = max(err, (o[r].float() - ref).abs().max().item())
    for _ in range(3):
        flashinfer.single_prefill_with_kv_cache(q, k, v, causal=True)
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(10):
        flashinfer.single_prefill_with_kv_cache(q, k, v, causal=True)
    b.record(); torch.cuda.synchronize()
    t = a.elapsed_time(b) / 10 / 1e3
    flop = 4 * seq * seq / 2 * hq * d
    key = f'seq{seq}_hq{hq}_hkv{hkv}_d{d}'
    res[key] = {'ms': t * 1e3, 'tflops': flop / t / 1e12, 'max_abs_err': err}
    print(key, res[key], flush=True)
json.dump(res, open(sys.argv[1], 'w'), indent=1)
