"""Pure-torch CPU stand-ins for DeepSeek inference/kernel.py (only to test capture.py logic on CPU; bf16 config)."""
import torch


def act_quant(x, block_size=128, scale_fmt=None, scale_dtype=torch.float32, inplace=False):
    if inplace:
        return x
    raise NotImplementedError


def fp4_act_quant(x, block_size=32, inplace=False):
    if inplace:
        return x
    raise NotImplementedError


def fp8_gemm(*a, **k):
    raise NotImplementedError


fp4_gemm = fp8_gemm


def sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale):
    b, s, h, d = q.shape
    idx = topk_idxs.long()
    valid = idx >= 0
    g = kv[torch.arange(b)[:, None, None], idx.clamp(min=0)]          # b,s,k,d
    sc = torch.einsum('bshd,bskd->bshk', q.float(), g.float()) * softmax_scale
    sc = sc.masked_fill(~valid[:, :, None, :], float('-inf'))
    sink = attn_sink.float()[None, None, :, None].expand(b, s, h, 1)
    p = torch.cat([sc, sink], -1).softmax(-1)[..., :-1]
    return torch.einsum('bshk,bskd->bshd', p, g.float()).to(q.dtype)


def hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult=4, sinkhorn_iters=20, eps=1e-6):
    hc = hc_mult
    pre = torch.sigmoid(mixes[..., :hc] * hc_scale[0] + hc_base[:hc]) + eps
    post = 2 * torch.sigmoid(mixes[..., hc:2 * hc] * hc_scale[1] + hc_base[hc:2 * hc])
    comb = (mixes[..., 2 * hc:] * hc_scale[2] + hc_base[2 * hc:]).unflatten(-1, (hc, hc))
    comb = comb.softmax(-1) + eps
    comb = comb / (comb.sum(-2, keepdim=True) + eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
    return pre, post, comb
