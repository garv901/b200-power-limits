"""Numerics + TP checks vs the plain-torch port of DeepSeek's reference Attention.

python check_numerics.py LAYER T [tp sizes...]
  - production forward (tp 1, live indexer) vs reference (reference's own indexer): rel err
  - indexer agreement: per-row Jaccard / identical-set fraction, production vs reference choice
  - production forward with the reference's choice replayed vs reference: rel err (isolates the indexer)
  - TP: sum over ranks of the partial outputs vs tp 1 output (replaying the tp1 choice)
"""
import json
import sys

import torch

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import ref_torch  # noqa: E402
from v4attn import COMPRESS_RATIOS, V4Attention, load_attn_weights  # noqa: E402


def rel(a, b):
    a, b = a.float(), b.float()
    return ((a - b).norm() / b.norm()).item()


def idx_agree(a, b, s):
    """a, b: (s, 1024) int, -1 = invalid. Returns (identical-set fraction over rows, mean Jaccard) for rows
    with more than 1024 valid candidates (the rows where the indexer actually chooses)."""
    rows = torch.arange(s, device=a.device)
    choose = (rows + 1) // 4 > 1024
    same, jac, n = 0, 0.0, 0
    for r in torch.nonzero(choose).flatten().tolist()[:: max(1, int(choose.sum()) // 2048)]:
        sa = set(a[r][a[r] >= 0].tolist())
        sb = set(b[r][b[r] >= 0].tolist())
        same += sa == sb
        jac += len(sa & sb) / max(1, len(sa | sb))
        n += 1
    return same / max(n, 1), jac / max(n, 1), n


def main():
    layer = int(sys.argv[1])
    T = int(sys.argv[2])
    tps = [int(t) for t in sys.argv[3:]] or [8]
    ratio = COMPRESS_RATIOS[layer]
    W = load_attn_weights(None, layer)
    Wd = {k.split(".attn.", 1)[1]: v.cuda() for k, v in W.items()}
    torch.manual_seed(1234)
    # realistic attn_in: RMS-normalised hidden state times attn_norm weight (Block.attn_norm output)
    from safetensors import safe_open
    import os
    from v4attn import _find_index
    idxf = _find_index(None)
    wmap = json.load(open(idxf))["weight_map"]
    with safe_open(os.path.join(os.path.dirname(idxf), wmap[f"layers.{layer}.attn_norm.weight"]), "pt") as f:
        attn_norm = f.get_tensor(f"layers.{layer}.attn_norm.weight").float().cuda()
    x = torch.randn(T, 7168, device="cuda")
    x = (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * attn_norm).to(torch.bfloat16)
    res = {"layer": layer, "ratio": ratio, "T": T, "x_rms": x.float().pow(2).mean().sqrt().item()}

    att = V4Attention(layer, W, tp_rank=0, tp_size=1)
    out = att.forward(x, [T]).clone()
    live = att.last_idx_topk.clone() if att.last_idx_topk is not None else None
    with torch.no_grad():
        ref, ref_idx = ref_torch.attention(x, Wd, layer, return_idx=True)
    res["rel_err_live"] = rel(out, ref)
    res["out_rms"] = out.float().pow(2).mean().sqrt().item()
    res["ref_rms"] = ref.float().pow(2).mean().sqrt().item()
    if ratio == 4:
        same, jac, n = idx_agree(live, ref_idx, T)
        res.update(idx_identical_frac=same, idx_jaccard=jac, idx_rows_checked=n)
        out_r = att.forward(x, [T], idx_topk=ref_idx.to(torch.int32))
        res["rel_err_replay_ref_idx"] = rel(out_r, ref)
        with torch.no_grad():
            ref_l = ref_torch.attention(x, Wd, layer, idx_topk=live)
        res["rel_err_ref_with_prod_idx"] = rel(out, ref_l)
    del att
    torch.cuda.empty_cache()
    for tp in tps:
        acc = torch.zeros(T, 7168, device="cuda", dtype=torch.float32)
        for r in range(tp):
            a = V4Attention(layer, W, tp_rank=r, tp_size=tp)
            acc += a.forward(x, [T], idx_topk=live).float()
            if r == 0 and live is not None:
                res[f"tp{tp}_rank0_indexer_identical_to_tp1"] = bool(torch.equal(a.last_idx_topk, live))
            del a
            torch.cuda.empty_cache()
        res[f"tp{tp}_rel_err_vs_tp1"] = rel(acc, out)
    print("RESULT", json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
