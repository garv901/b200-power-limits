"""Plain-torch port of DeepSeek's reference V4 Attention.forward (inference/model.py + kernel.py from
huggingface.co/deepseek-ai/DeepSeek-V4-Pro), world_size 1, prefill from start_pos 0, one prompt.

Mirrors the reference numerics: block-wise FP8 activation quant (ue8m0 scales) feeding FP8 GEMMs,
FP8 simulation of the non-RoPE KV dims (block 64), FP4 simulation (block 32) of the indexer q / kv after
the Hadamard rotation, fp32 compressor, bf16 sparse attention with attn_sink. The tilelang kernels are
replaced by torch ops computing the same math; the sparse attention is evaluated in query chunks.
"""
import math

import torch
import torch.nn.functional as F

from v4attn import (COMPRESS_RATIOS, DIM, EPS, HEAD_DIM, IDX_HEAD_DIM, IDX_HEADS, IDX_TOPK, N_HEADS, O_GROUPS,
                    O_LORA, ROPE_DIM, WINDOW, COMPRESS_ROPE_THETA, ORIGINAL_SEQ_LEN, ROPE_FACTOR, BETA_FAST,
                    BETA_SLOW)

FP8_MAX = 448.0


def _round_scale(amax, qmax):
    # fast_round_scale: 2^ceil(log2(amax / qmax))
    return torch.exp2(torch.ceil(torch.log2(amax / qmax)))


def act_quant(x, block, round_scale=True):
    """returns (dequantized bf16-valued fp32 tensor of fp8 codes * scale). inplace=True semantics."""
    shp = x.shape
    xf = x.float().reshape(*shp[:-1], shp[-1] // block, block)
    amax = xf.abs().amax(-1, keepdim=True).clamp_min(1e-4)
    s = _round_scale(amax, FP8_MAX) if round_scale else amax / FP8_MAX
    q = (xf / s).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).float()
    return q, s, shp


def act_quant_inplace(x, block):
    q, s, shp = act_quant(x, block)
    x.copy_((q * s).reshape(shp).to(x.dtype))
    return x


_E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def fp4_act_quant_inplace(x, block=32):
    shp = x.shape
    xf = x.float().reshape(*shp[:-1], shp[-1] // block, block)
    amax = xf.abs().amax(-1, keepdim=True).clamp_min(6 * 2.0**-126)
    s = _round_scale(amax, 6.0)
    y = (xf / s).clamp(-6, 6)
    grid = _E2M1.to(x.device)
    a = y.abs()
    # round to the nearest e2m1 value (exact midpoints go down; the cvt instruction rounds them to even)
    idx = torch.bucketize(a, (grid[1:] + grid[:-1]) / 2, right=False)
    q = grid[idx] * torch.sign(y)
    x.copy_((q * s).reshape(shp).to(x.dtype))
    return x


def fp8_linear(x, w, ws):
    """reference linear(): act_quant(x, 128, ue8m0) then fp8_gemm with 128x128 weight block scales."""
    q, s, shp = act_quant(x, 128)
    xd = (q * s).reshape(-1, shp[-1])
    wd = (w.float().view(w.shape[0] // 128, 128, w.shape[1] // 128, 128) * ws.float()[:, None, :, None]).view(w.shape)
    return (xd @ wd.t()).to(torch.bfloat16).view(*shp[:-1], w.shape[0])


def rmsnorm(x, w, eps=EPS):
    xf = x.float()
    xf = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
    return (w.float() * xf).to(x.dtype)


def precompute_freqs_cis(dim, seqlen, original_seq_len, base, factor, beta_fast, beta_slow):
    def find_correction_dim(num_rotations, dim, base, max_seq_len):
        return dim * math.log(max_seq_len / (num_rotations * 2 * math.pi)) / (2 * math.log(base))

    def find_correction_range(low_rot, high_rot, dim, base, max_seq_len):
        low = math.floor(find_correction_dim(low_rot, dim, base, max_seq_len))
        high = math.ceil(find_correction_dim(high_rot, dim, base, max_seq_len))
        return max(low, 0), min(high, dim - 1)

    def linear_ramp_factor(mn, mx, dim):
        if mn == mx:
            mx += 0.001
        return torch.clamp((torch.arange(dim, dtype=torch.float32) - mn) / (mx - mn), 0, 1)

    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    if original_seq_len > 0:
        low, high = find_correction_range(beta_fast, beta_slow, dim, base, original_seq_len)
        smooth = 1 - linear_ramp_factor(low, high, dim // 2)
        freqs = freqs / factor * (1 - smooth) + freqs * smooth
    t = torch.arange(seqlen)
    freqs = torch.outer(t, freqs)
    return torch.polar(torch.ones_like(freqs), freqs)


def apply_rotary_emb(x, freqs_cis, inverse=False):
    """x: [s, ..., rd] (in place)."""
    y = x
    xc = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)))
    if inverse:
        freqs_cis = freqs_cis.conj()
    shape = [xc.size(0)] + [1] * (xc.ndim - 2) + [xc.size(-1)]
    xc = torch.view_as_real(xc * freqs_cis.view(shape)).flatten(-2)
    y.copy_(xc)
    return y


def hadamard(x):
    n = x.size(-1)
    H = torch.ones(1, 1, device=x.device)
    while H.size(0) < n:
        H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    return (x.float() @ H.t() * n**-0.5).to(x.dtype)


def compressor(x, Wp, ratio, head_dim, rotate, freqs_cis):
    """Compressor.forward(start_pos=0), bsz 1. x: [s, dim] bf16 -> [s // ratio, head_dim] bf16 (or None)."""
    s = x.size(0)
    overlap = ratio == 4
    d = head_dim
    xf = x.float()
    kv = xf @ Wp["wkv.weight"].float().t()
    score = xf @ Wp["wgate.weight"].float().t()
    ape = Wp["ape"].float()
    cutoff = s - s % ratio
    kv, score = kv[:cutoff], score[:cutoff]
    kv = kv.unflatten(0, (-1, ratio))
    score = score.unflatten(0, (-1, ratio)) + ape
    if overlap:
        def ot(t, value):
            n = t.size(0)
            nt = t.new_full((n, 2 * ratio, d), value)
            nt[:, ratio:] = t[:, :, d:]
            nt[1:, :ratio] = t[:-1, :, :d]
            return nt
        kv = ot(kv, 0)
        score = ot(score, float("-inf"))
    kv = (kv * score.softmax(dim=1)).sum(dim=1)
    kv = rmsnorm(kv.to(torch.bfloat16), Wp["norm.weight"])
    apply_rotary_emb(kv[..., -ROPE_DIM:], freqs_cis[:cutoff:ratio])
    if rotate:
        kv = hadamard(kv)
        fp4_act_quant_inplace(kv, 32)
    else:
        act_quant_inplace(kv[..., :-ROPE_DIM], 64)
    return kv


def indexer(x, qr, W, freqs_cis, offset, chunk=1024):
    s = x.size(0)
    ratio = 4
    q = fp8_linear(qr, W["indexer.wq_b.weight"], W["indexer.wq_b.scale"]).unflatten(-1, (IDX_HEADS, IDX_HEAD_DIM))
    apply_rotary_emb(q[..., -ROPE_DIM:], freqs_cis[:s])
    q = hadamard(q)
    fp4_act_quant_inplace(q, 32)
    Wc = {k[len("indexer.compressor."):]: v for k, v in W.items() if k.startswith("indexer.compressor.")}
    kvc = compressor(x, Wc, ratio, IDX_HEAD_DIM, True, freqs_cis)  # [s//4, 128]
    weights = F.linear(x, W["indexer.weights_proj.weight"]).float() * (IDX_HEAD_DIM**-0.5 * IDX_HEADS**-0.5)
    nc = s // ratio
    k = min(IDX_TOPK, nc)
    out = torch.empty(s, k, dtype=torch.int64, device=x.device)
    pos = torch.arange(s, device=x.device)
    for a in range(0, s, chunk):
        b = min(s, a + chunk)
        sc = torch.einsum("shd,td->sht", q[a:b].float(), kvc.float())
        sc = (sc.relu_() * weights[a:b].unsqueeze(-1)).sum(1)
        mask = torch.arange(nc, device=x.device)[None, :] >= (pos[a:b, None] + 1) // ratio
        sc = sc.masked_fill(mask, float("-inf"))
        top = sc.topk(k, dim=-1)[1]
        m2 = top >= (pos[a:b, None] + 1) // ratio
        out[a:b] = torch.where(m2, -1, top)
    return out  # compressed index within the prompt (offset NOT added), -1 invalid


def attention(x, W, layer_id, idx_topk=None, chunk=256, return_idx=False):
    """Reference Attention.forward(x[None], start_pos=0)[0] for one prompt. x: [s, 7168] bf16 on cuda."""
    ratio = COMPRESS_RATIOS[layer_id]
    s = x.size(0)
    dev = x.device
    freqs_cis = precompute_freqs_cis(ROPE_DIM, max(s, 1) + 128, ORIGINAL_SEQ_LEN, COMPRESS_ROPE_THETA, ROPE_FACTOR,
                                     BETA_FAST, BETA_SLOW).to(dev)
    qr = rmsnorm(fp8_linear(x, W["wq_a.weight"], W["wq_a.scale"]), W["q_norm.weight"])
    q = fp8_linear(qr, W["wq_b.weight"], W["wq_b.scale"]).unflatten(-1, (N_HEADS, HEAD_DIM))
    q = (q.float() * torch.rsqrt(q.float().square().mean(-1, keepdim=True) + EPS)).to(torch.bfloat16)
    apply_rotary_emb(q[..., -ROPE_DIM:], freqs_cis[:s])
    kv = rmsnorm(fp8_linear(x, W["wkv.weight"], W["wkv.scale"]), W["kv_norm.weight"])
    apply_rotary_emb(kv[..., -ROPE_DIM:], freqs_cis[:s])
    act_quant_inplace(kv[..., :-ROPE_DIM], 64)
    # window indices
    base = torch.arange(s, device=dev)[:, None]
    win = (base - WINDOW + 1).clamp(0) + torch.arange(min(s, WINDOW), device=dev)
    win = torch.where(win > base, -1, win)
    offset = s
    idx_live = None
    if ratio == 4:
        idx_live = indexer(x, qr, W, freqs_cis, offset)
        cidx = idx_live if idx_topk is None else idx_topk.long()
    else:
        nc = s // ratio
        m = torch.arange(nc, device=dev).repeat(s, 1)
        cidx = torch.where(m >= (torch.arange(1, s + 1, device=dev)[:, None]) // ratio, -1, m)
    cidx = torch.where(cidx >= 0, cidx + offset, -1)
    topk = torch.cat([win, cidx], -1)
    Wc = {k[len("compressor."):]: v for k, v in W.items() if k.startswith("compressor.")}
    kvc = compressor(x, Wc, ratio, HEAD_DIM, False, freqs_cis)
    kv_all = torch.cat([kv, kvc], 0)  # [s + s//ratio, 512] bf16
    sink = W["attn_sink"].float()
    o = torch.empty(s, N_HEADS, HEAD_DIM, dtype=torch.bfloat16, device=dev)
    scale = HEAD_DIM**-0.5
    for a in range(0, s, chunk):
        b = min(s, a + chunk)
        idx = topk[a:b]
        valid = idx >= 0
        g = kv_all[idx.clamp(min=0)].float()  # [c, k, 512]
        sc = torch.einsum("chd,ckd->chk", q[a:b].float(), g) * scale
        sc = sc.masked_fill(~valid[:, None, :], float("-inf"))
        mx = torch.maximum(sc.amax(-1), sink[None, :])
        p = torch.exp(sc - mx[..., None])
        den = p.sum(-1) + torch.exp(sink[None, :] - mx)
        # the kernel casts P to bf16 before the PV gemm
        o[a:b] = (torch.einsum("chk,ckd->chd", p.to(torch.bfloat16).float(), g) / den[..., None]).to(torch.bfloat16)
    apply_rotary_emb(o[..., -ROPE_DIM:], freqs_cis[:s], inverse=True)
    o = o.view(s, O_GROUPS, -1)
    wo_a = W["wo_a.weight"]
    wo_a = (wo_a.float().view(wo_a.shape[0] // 128, 128, wo_a.shape[1] // 128, 128)
            * W["wo_a.scale"].float()[:, None, :, None]).view(wo_a.shape).to(torch.bfloat16)
    o = torch.einsum("sgd,grd->sgr", o, wo_a.view(O_GROUPS, O_LORA, -1))
    out = fp8_linear(o.flatten(1), W["wo_b.weight"], W["wo_b.scale"])
    return (out, idx_live) if return_idx else out
