"""Chunked prefill (prefix + extend) of V4Attention vs the one-shot forward, and timing of the chunks.

python check_chunk.py LAYER [--T 16384] [--split 8192] [--seconds 2] [--extra-splits 8190,8100]

Numerics (real weights, x = RMS-normalised randn * attn_norm, the input of Attention.forward):
  one-shot forward(x, [T]) vs chunk A = forward(x[:s], [T], chunk=(0, s)) then chunk B =
  forward(x[s:], [T], chunk=(s, T)), for the TBO-child metadata (tbo=True, paged indexer) and the plain
  chunked-prefill metadata (tbo=False). Live indexer (each its own choice) and replayed one-shot choice.
  Indexer: identical-set fraction / Jaccard of chunk rows vs one-shot rows, on rows that choose.
  Extra splits (not multiples of 4 / 128) exercise the compressor state carry-over.
Timing (2 s loops, CUDA events at the marks): one-shot, and A then B back to back, real and zero data, with
  the one-shot real choice replayed.
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench import make_x  # noqa: E402
from v4attn import COMPRESS_RATIOS, IDX_TOPK, WINDOW, V4Attention, load_attn_weights  # noqa: E402

STAGES = ["1_qkv_proj", "2_compress_index", "3_attn", "4_o_proj"]


def rel(a, b):
    a, b = a.float(), b.float()
    return ((a - b).norm() / b.norm()).item()


def idx_agree(a, b, row0):
    """a, b: (n, 1024) choices for prompt rows row0..row0+n-1. Over rows with > 1024 candidates:
    (identical-set fraction, mean Jaccard, rows). Every row is checked."""
    n = a.shape[0]
    pos = torch.arange(row0, row0 + n, device=a.device)
    choose = (pos + 1) // 4 > IDX_TOPK
    a, b = a[choose].long(), b[choose].long()
    if a.shape[0] == 0:
        return None, None, 0
    sa, sb = a.sort(1)[0], b.sort(1)[0]
    same = (sa == sb).all(1).float().mean().item()
    # Jaccard via bitmap over compressed index (prompt has <= T/4 compressed tokens)
    m = int(max(sa.max().item(), sb.max().item())) + 2
    ba = torch.zeros(a.shape[0], m, dtype=torch.bool, device=a.device)
    bb = torch.zeros_like(ba)
    ba.scatter_(1, (a + 1).clamp_min(0), True)  # -1 -> column 0 (dropped below)
    bb.scatter_(1, (b + 1).clamp_min(0), True)
    ba[:, 0] = False
    bb[:, 0] = False
    inter = (ba & bb).sum(1).float()
    union = (ba | bb).sum(1).float().clamp_min(1)
    return same, (inter / union).mean().item(), int(a.shape[0])


def run_chunks(att, x, T, s, tbo, idx=None, mark_a=None, mark_b=None):
    ia = None if idx is None else idx[:s]
    ib = None if idx is None else idx[s:]
    oa = att.forward(x[:s], [T], idx_topk=ia, mark=mark_a, chunk=(0, s), tbo=tbo)
    la = None if att.last_idx_topk is None else att.last_idx_topk.clone()
    ob = att.forward(x[s:], [T], idx_topk=ib, mark=mark_b, chunk=(s, T), tbo=tbo)
    lb = None if att.last_idx_topk is None else att.last_idx_topk.clone()
    return oa.clone(), ob.clone(), la, lb


def regions(a, b, s, T):
    """rel err of B rows by region: the first 128 rows (their SWA window reaches into the prefix), the first
    512 rows, and the rest."""
    return {"B_rows_0_128": rel(a[s:s + WINDOW], b[s:s + WINDOW]), "B_rows_0_512": rel(a[s:s + 512], b[s:s + 512]),
            "B_rows_512_end": rel(a[s + 512:], b[s + 512:])}


def numerics(att, x, T, s, ratio, res_prefix, res, tbo_list=(True, False), ref=None):
    one = att.forward(x, [T]).clone()
    live = None if att.last_idx_topk is None else att.last_idx_topk.clone()
    res[f"{res_prefix}oneshot_nan"] = bool(one.isnan().any())
    for tbo in tbo_list:
        k = f"{res_prefix}{'tbo' if tbo else 'chunked'}"
        oa, ob, la, lb = run_chunks(att, x, T, s, tbo)
        cat = torch.cat([oa, ob])
        r = {"rel_err_live": rel(cat, one), "rel_err_A_live": rel(oa, one[:s]), "rel_err_B_live": rel(ob, one[s:]),
             "nan": bool(cat.isnan().any()), "bitwise_equal_A": bool(torch.equal(oa, one[:s])),
             "regions_live": regions(cat, one, s, T)}
        if ref is not None:
            r["rel_err_vs_reference_live"] = rel(cat, ref)
            r["rel_err_B_vs_reference_live"] = rel(ob, ref[s:])
        if live is not None:
            same, jac, n = idx_agree(lb, live[s:], s)
            r.update(idxB_identical_frac=same, idxB_jaccard=jac, idxB_rows=n)
            same, jac, n = idx_agree(la, live[:s], 0)
            r.update(idxA_identical_frac=same, idxA_jaccard=jac, idxA_rows=n)
            oa2, ob2, _, _ = run_chunks(att, x, T, s, tbo, idx=live)
            one2 = att.forward(x, [T], idx_topk=live)
            cat2 = torch.cat([oa2, ob2])
            r["rel_err_replay"] = rel(cat2, one2)
            r["rel_err_B_replay"] = rel(ob2, one2[s:])
            r["bitwise_equal_replay"] = bool(torch.equal(cat2, one2))
            r["regions_replay"] = regions(cat2, one2, s, T)
        res[k] = r
        print(k, json.dumps(r), flush=True)
    return one, live


def stale_pool_control(att, x, T, splits, live, res):
    """The pool is shared with the one-shot forward. To show chunk B reads only what chunk A wrote (and not
    leftovers of an earlier one-shot of the same x), first fill every pool slot of the prompt with OTHER
    data (one-shot on a shuffled x), then run A, B on x and compare with the one-shot on x (same replayed
    choice): must be bitwise equal."""
    ref = att.forward(x, [T], idx_topk=live).clone()
    g = torch.Generator(device="cuda").manual_seed(11)
    xo = x[torch.randperm(T, device="cuda", generator=g)]
    out = {}
    for s in splits:
        att.forward(xo, [T], idx_topk=live)  # poison: KV, compressed KV, indexer K, compressor state
        oa, ob, _, _ = run_chunks(att, x, T, s, True, idx=live)
        cat = torch.cat([oa, ob])
        out[str(s)] = {"bitwise_equal": bool(torch.equal(cat, ref)), "rel_err": rel(cat, ref)}
    res["stale_pool_control"] = out
    print("stale_pool_control", json.dumps(out), flush=True)


def negative_control(att, x, T, s, live, res):
    """Chunk B after chunk A ran on DIFFERENT tokens: if B really reads the prefix (SWA KV, compressed KV,
    indexer K, compressor state) from the pool, its output must move far from the one-shot rows."""
    one = att.forward(x, [T], idx_topk=live).clone()
    g = torch.Generator(device="cuda").manual_seed(7)
    xo = x[torch.randperm(s, device="cuda", generator=g)]  # same rows, shuffled: same statistics, other prefix
    att.forward(xo, [T], idx_topk=None if live is None else live[:s], chunk=(0, s))
    ob = att.forward(x[s:], [T], idx_topk=None if live is None else live[s:], chunk=(s, T)).clone()
    r = {"rel_err_B_wrong_prefix": rel(ob, one[s:]), "regions": regions(torch.cat([one[:s], ob]), one, s, T)}
    res["negative_control_wrong_prefix"] = r
    print("negative_control", json.dumps(r), flush=True)


def time_loop(fn_list, seconds):
    """fn_list: list of callables f(mark). Runs them in order each iteration; returns per-fn per-stage ms."""
    for _ in range(2):
        for f in fn_list:
            f(None)
    torch.cuda.synchronize()
    allev = []
    t_end = time.time() + seconds
    while time.time() < t_end:
        it = []
        for f in fn_list:
            evs = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
            f(lambda k, evs=evs: evs[k].record())
            it.append(evs)
        allev.append(it)
        if len(allev) > 8:
            allev[-8][-1][4].synchronize()
    torch.cuda.synchronize()
    n = len(allev)
    out = []
    for j in range(len(fn_list)):
        sums = [0.0] * 4
        for it in allev:
            for k in range(4):
                sums[k] += it[j][k].elapsed_time(it[j][k + 1])
        per = {STAGES[k]: sums[k] / n for k in range(4)}
        per["total"] = sum(sums) / n
        out.append(per)
    return n, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("layer", type=int)
    ap.add_argument("--T", type=int, default=16384)
    ap.add_argument("--split", type=int, default=8192)
    ap.add_argument("--seconds", type=float, default=2.0)
    ap.add_argument("--extra-splits", default="8190,8100")
    ap.add_argument("--no-timing", action="store_true")
    ap.add_argument("--no-ref", action="store_true")
    ap.add_argument("--out", default=None, help="write the RESULT json here")
    a = ap.parse_args()
    layer, T, s = a.layer, a.T, a.split
    ratio = COMPRESS_RATIOS[layer]
    W = load_attn_weights(None, layer)
    x = make_x(T, layer, 100)
    res = {"layer": layer, "ratio": ratio, "T": T, "split": s, "gpu": torch.cuda.get_device_name()}

    # DeepSeek reference (plain-torch port, ref_torch.py) on the whole prompt, as an independent check
    ref = None
    if not a.no_ref:
        import ref_torch
        Wd = {k.split(".attn.", 1)[1]: v.cuda() for k, v in W.items()}
        with torch.no_grad():
            ref = ref_torch.attention(x, Wd, layer)
        del Wd
        torch.cuda.empty_cache()

    att = V4Attention(layer, W, data="real")
    one, live = numerics(att, x, T, s, ratio, "", res, ref=ref)
    if ref is not None:
        res["oneshot_rel_err_vs_reference_live"] = rel(one, ref)
        res["oneshot_B_rows_rel_err_vs_reference_live"] = rel(one[s:], ref[s:])
    # run-to-run noise of the live one-shot (top-k output order is not deterministic) as the baseline
    one_b = att.forward(x, [T]).clone()
    res["oneshot_live_rerun_rel_err"] = rel(one_b, one)
    res["oneshot_live_rerun_B_rows_rel_err"] = rel(one_b[s:], one[s:])
    if live is not None:
        lb2 = att.last_idx_topk
        res["oneshot_live_rerun_idx_identical_frac"] = idx_agree(lb2, live, 0)[0]
        res["oneshot_live_rerun_idx_order_identical_frac"] = float((lb2 == live).all(1).float().mean())
    del one_b
    for s2 in [int(v) for v in a.extra_splits.split(",") if v]:
        numerics(att, x, T, s2, ratio, f"split{s2}_", res, tbo_list=(True, False), ref=ref)
    negative_control(att, x, T, s, live, res)
    stale_pool_control(att, x, T, [s] + [int(v) for v in a.extra_splits.split(",") if v], live, res)
    # chunk metadata is keyed by chunk: re-running the one-shot after chunks still matches
    one_again = att.forward(x, [T])
    res["oneshot_rerun_bitwise_equal"] = bool(torch.equal(one_again, one))
    del att
    torch.cuda.empty_cache()

    # zero data, no replay: must not crash / NaN; with replay: same
    zatt = V4Attention(layer, W, data="zero")
    xz = torch.zeros_like(x)
    for tbo in (True, False):
        oa, ob, _, _ = run_chunks(zatt, xz, T, s, tbo)
        res[f"zero_live_{'tbo' if tbo else 'chunked'}_nan"] = bool(oa.isnan().any() or ob.isnan().any())
        oa, ob, la, lb = run_chunks(zatt, xz, T, s, tbo, idx=live)
        res[f"zero_replay_{'tbo' if tbo else 'chunked'}_nan"] = bool(oa.isnan().any() or ob.isnan().any())
    del zatt
    torch.cuda.empty_cache()
    print("NUMERICS", json.dumps(res), flush=True)
    if a.no_timing:
        print("RESULT", json.dumps(res), flush=True)
        if a.out:
            json.dump(res, open(a.out, "w"), indent=1)
        return

    res["timing"] = {}
    for mode in ("real", "zero"):
        att = V4Attention(layer, W, data=mode)
        xm = x if mode == "real" else torch.zeros_like(x)
        tm = {}
        n, (t1,) = time_loop([lambda m: att.forward(xm, [T], idx_topk=live, mark=m)], a.seconds)
        tm["oneshot"] = dict(t1, iters=n)
        for tbo in (True, False):
            ia = None if live is None else live[:s]
            ib = None if live is None else live[s:]
            n, (ta, tb) = time_loop([
                lambda m: att.forward(xm[:s], [T], idx_topk=ia, mark=m, chunk=(0, s), tbo=tbo),
                lambda m: att.forward(xm[s:], [T], idx_topk=ib, mark=m, chunk=(s, T), tbo=tbo),
            ], a.seconds)
            tab = {k: ta[k] + tb[k] for k in ta}
            tm["tbo" if tbo else "chunked"] = {"A": ta, "B": tb, "A+B": tab, "iters": n,
                                               "A+B_over_oneshot": tab["total"] / t1["total"]}
        res["timing"][mode] = tm
        print(mode, json.dumps(tm), flush=True)
        del att
        torch.cuda.empty_cache()
    print("RESULT", json.dumps(res), flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
