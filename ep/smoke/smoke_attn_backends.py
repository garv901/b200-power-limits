"""Smoke (1 GPU): FlashInfer ragged causal prefill with each Blackwell backend; pick the fastest correct one.
usage: python smoke_attn_backends.py <out.json>"""
import json, sys, traceback
import torch, flashinfer

BACKENDS = ['fa2', 'cutlass', 'cudnn', 'cute-dsl', 'trtllm-gen']
CASES = [(16384, 64, 8, 128), (16384, 16, 2, 256)]


def ref_rows(q, k, v, rows, d):
    hq, hkv = q.shape[1], k.shape[1]
    kk = k.repeat_interleave(hq // hkv, dim=1).float(); vv = v.repeat_interleave(hq // hkv, dim=1).float()
    out = []
    for r in rows:
        s = torch.einsum('hd,khd->hk', q[r].float(), kk[:r + 1]) / d ** 0.5
        out.append(torch.einsum('hk,khd->hd', s.softmax(-1), vv[:r + 1]))
    return out


res = {}
ws = torch.empty(512 << 20, dtype=torch.uint8, device='cuda')
for seq, hq, hkv, d in CASES:
    q = torch.randn(seq, hq, d, dtype=torch.bfloat16, device='cuda')
    k = torch.randn(seq, hkv, d, dtype=torch.bfloat16, device='cuda')
    v = torch.randn(seq, hkv, d, dtype=torch.bfloat16, device='cuda')
    rows = [0, seq // 2, seq - 1]
    refs = ref_rows(q, k, v, rows, d)
    ind = torch.tensor([0, seq], dtype=torch.int32, device='cuda')
    for b in BACKENDS:
        key = f'{b}_seq{seq}_hq{hq}_hkv{hkv}_d{d}'
        try:
            w = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(ws, 'NHD', backend=b)
            w.plan(ind, ind, hq, hkv, d, causal=True, q_data_type=torch.bfloat16)
            o = w.run(q, k, v)
            err = max((o[r].float() - ref).abs().max().item() for r, ref in zip(rows, refs))
            for _ in range(3):
                w.run(q, k, v)
            torch.cuda.synchronize()
            a, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            for _ in range(10):
                w.run(q, k, v)
            e.record(); torch.cuda.synchronize()
            t = a.elapsed_time(e) / 10 / 1e3
            res[key] = {'ms': t * 1e3, 'tflops': 4 * seq * seq / 2 * hq * d / t / 1e12, 'max_abs_err': err}
        except Exception as ex:
            res[key] = {'error': f'{type(ex).__name__}: {str(ex)[:300]}'}
        print(key, res[key], flush=True)
json.dump(res, open(sys.argv[1], 'w'), indent=1)
