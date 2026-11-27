#!/usr/bin/env python3
"""Check a captured trace dir and print sanity stats (shapes, routing balance under EP8, indexer stats, RMS, sizes).
  python check_trace.py /work/trace [--ep 8] [--json out.json]
"""
import argparse, json, os

import torch

ap = argparse.ArgumentParser()
ap.add_argument('dir')
ap.add_argument('--ep', type=int, default=8)
ap.add_argument('--json', default='')
ap.add_argument('--layers', default='')
a = ap.parse_args()

meta = json.load(open(os.path.join(a.dir, 'meta.json')))
S, n, T = meta['seq_len'], meta['n_seqs'], meta['tokens']
E, K, KI = meta['n_routed_experts'], meta['topk'], meta['index_topk']
tok = torch.load(os.path.join(a.dir, 'token_ids.pt'))
assert tok.shape == (T,) and tok.dtype == torch.int32
ratios = meta['compress_ratios']
layers = [int(x) for x in a.layers.split(',')] if a.layers else range(meta['n_layers'])
rows, hash_map = [], {}
t_pos = torch.arange(S)
nvalid_expect = torch.clamp((t_pos + 1) // 4, max=KI)        # valid compressed candidates per token, capped at topk
print(f'{"L":>3} {"ratio":>5} {"GB":>6} {"rms_attn":>8} {"rms_moe":>8} {"ep_max/mean":>11} {"ep_min/mean":>11} '
      f'{"exp_max/mean":>12} {"w_sum":>6} {"idx_valid":>9} {"idx_recent%":>11}')
for l in layers:
    f = os.path.join(a.dir, f'L{l:02d}.pt')
    d = torch.load(f)
    assert d['attn_in'].shape == (T, meta['dim']) and d['attn_in'].dtype == torch.bfloat16
    assert d['moe_in'].shape == (T, meta['dim']) and d['moe_in'].dtype == torch.bfloat16
    assert d['topk_idx'].shape == (T, K) and d['topk_idx'].dtype == torch.int32
    assert d['topk_w'].shape == (T, K) and d['topk_w'].dtype == torch.float32
    idx = d['topk_idx'].long()
    assert idx.min() >= 0 and idx.max() < E
    cnt = torch.bincount(idx.flatten(), minlength=E).float()             # token-expert pairs per expert
    per_gpu = cnt.view(a.ep, -1).sum(1)                                  # EP: experts [E/ep*r, E/ep*(r+1))
    wsum = d['topk_w'].sum(1)
    r = dict(layer=l, ratio=ratios[l], gb=os.path.getsize(f) / 1e9,
             rms_attn=d['attn_in'].float().pow(2).mean().sqrt().item(),
             rms_moe=d['moe_in'].float().pow(2).mean().sqrt().item(),
             ep_max_over_mean=(per_gpu.max() / per_gpu.mean()).item(),
             ep_min_over_mean=(per_gpu.min() / per_gpu.mean()).item(),
             ep_pairs_per_gpu=per_gpu.long().tolist(),
             expert_max_over_mean=(cnt.max() / cnt.mean()).item(),
             experts_unused=int((cnt == 0).sum()),
             w_sum_mean=wsum.mean().item(), finite=bool(torch.isfinite(d['attn_in'].float()).all()
                                                        and torch.isfinite(d['moe_in'].float()).all()))
    if l < meta['n_hash_layers']:
        # hash routing must be a function of the token id
        u, inv = torch.unique(tok, return_inverse=True)
        first = torch.full((u.numel(),), -1, dtype=torch.long).scatter_(0, inv.flip(0), torch.arange(T).flip(0))
        assert torch.equal(idx, idx[first[inv]]), 'hash routing not a function of token'
        r['hash_ok'] = True
    if ratios[l] == 4:
        it = d['idx_topk']
        assert it.shape == (T, KI) and it.dtype == torch.int32
        it = it.view(n, S, KI).long()
        valid = it >= 0
        nv = valid.sum(-1)
        assert torch.equal(nv, nvalid_expect.expand(n, S)), 'valid count != min(1024,(t+1)//4)'
        lim = ((t_pos + 1) // 4)[None, :, None]
        assert bool((it[valid.logical_not()] == -1).all()) and bool(((it < lim) | ~valid).all()), 'index out of causal range'
        # valid entries first, unique per row
        assert bool((valid[..., :-1] | ~valid[..., 1:]).all())
        srt = it.sort(-1).values
        assert bool(((srt[..., 1:] != srt[..., :-1]) | (srt[..., 1:] < 0)).all()), 'duplicate indices'
        # how much of the selection is in the most recent 1024 compressed tokens (tokens with > 1024 candidates)
        m = (t_pos + 1) // 4 > KI
        recent = (it >= (lim - KI)) & valid
        r['idx_recent_frac'] = (recent[:, m].sum() / valid[:, m].sum()).item()
        r['idx_pruned_tokens_frac'] = m.float().mean().item()
        r['idx_valid_mean'] = nv.float().mean().item()
    else:
        assert 'idx_topk' not in d
    rows.append(r)
    print(f'{l:>3} {ratios[l]:>5} {r["gb"]:>6.2f} {r["rms_attn"]:>8.3f} {r["rms_moe"]:>8.3f} {r["ep_max_over_mean"]:>11.3f} '
          f'{r["ep_min_over_mean"]:>11.3f} {r["expert_max_over_mean"]:>12.2f} {r["w_sum_mean"]:>6.3f} '
          f'{r.get("idx_valid_mean", float("nan")):>9.1f} {100 * r.get("idx_recent_frac", float("nan")):>11.1f}', flush=True)
    del d
tot = sum(os.path.getsize(os.path.join(a.dir, x)) for x in os.listdir(a.dir) if os.path.isfile(os.path.join(a.dir, x)))
print(f'total size {tot / 1e9:.1f} GB; head stats:', json.dumps(meta.get('head_stats'), indent=None)[:2000])
if a.json:
    json.dump(dict(rows=rows, total_gb=tot / 1e9), open(a.json, 'w'), indent=1)
