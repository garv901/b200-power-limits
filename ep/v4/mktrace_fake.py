"""Synthetic trace in PLAN.md format for harness smoke tests (before the real capture exists).
  python mktrace_fake.py --ckpt /dev/shm/hf --out /work/v4main/faketrace --layers 4
hidden states: N(0,1) bf16; topk: the real router of each layer on them; idx_topk: random valid causal choice.
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'moe'))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'attn'))
import torch
import v4moe as V
from v4attn import COMPRESS_RATIOS

p = argparse.ArgumentParser()
p.add_argument('--ckpt', required=True); p.add_argument('--out', required=True); p.add_argument('--layers', type=int, default=4)
p.add_argument('--seq', type=int, default=16384); p.add_argument('--n', type=int, default=8)
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
T = a.seq * a.n
g = torch.Generator(device='cuda'); g.manual_seed(0)
tok = torch.randint(0, 129280, (T,), device='cuda', generator=g)
torch.save(tok.int().cpu(), os.path.join(a.out, 'token_ids.pt'))
json.dump({'seq_len': a.seq, 'n_seqs': a.n, 'tokens': T, 'source': 'synthetic', 'compress_ratios': COMPRESS_RATIOS[:a.layers],
           'n_hash_layers': V.N_HASH}, open(os.path.join(a.out, 'meta.json'), 'w'))
ck = V.Ckpt(a.ckpt)
for l in range(a.layers):
    x = torch.randn(T, V.H, device='cuda', generator=g).to(torch.bfloat16)
    r = V.Router(V.load_gate(ck, l), l)
    r(x, tok, None, None)
    ids = r.last_live_ids
    gate = r.g
    sc = torch.nn.functional.softplus(torch.nn.functional.linear(x.float(), gate['w'].float())).sqrt()
    w = sc.gather(1, ids); w = w / w.sum(-1, keepdim=True) * V.ROUTE_SCALE
    d = {'attn_in': x.cpu(), 'moe_in': x.cpu(), 'topk_idx': ids.int().cpu(), 'topk_w': w.float().cpu()}
    if COMPRESS_RATIOS[l] == 4:
        pos = torch.arange(a.seq, device='cuda')
        ncomp = (pos + 1) // 4                                     # valid compressed tokens for each position
        rnd = torch.rand(a.seq, 1024, device='cuda', generator=g)
        cand = (rnd * ncomp.clamp(min=1).unsqueeze(1)).long()      # random valid indices (duplicates possible but rare)
        cand = torch.where(torch.arange(1024, device='cuda') < ncomp.unsqueeze(1), cand, -1)
        # rows with <= 1024 candidates take all of them, in order (what the indexer does there)
        full = torch.arange(1024, device='cuda').expand(a.seq, 1024)
        cand = torch.where((ncomp <= 1024).unsqueeze(1), torch.where(full < ncomp.unsqueeze(1), full, -1), cand)
        d['idx_topk'] = cand.int().repeat(a.n, 1).cpu()
    torch.save(d, os.path.join(a.out, f'L{l:02d}.pt'))
    print('layer', l, 'ratio', COMPRESS_RATIOS[l], flush=True)
