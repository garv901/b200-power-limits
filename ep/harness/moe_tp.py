"""TP MoE prefill harness: the TP arm of the EP vs TP comparison (plans/ep_straggler.md, "TP arm").

Same model shapes, same routing, same per-GPU FLOPs as moe_ep.py, but tensor parallel:
  - every rank holds the full batch: tokens_per_rank * tp tokens (the EP run's global batch);
  - attention: the heads are split over the ranks (hq/tp, hkv/tp), then an all-reduce of the hidden states
    (stands in for the o_proj all-reduce);
  - experts: every rank holds all experts with the intermediate dim split (inter/tp), Megatron style:
    permute (sort the token copies by expert, aligned for DeepGEMM) -> DeepGEMM gate_up -> fused SwiGLU+FP8 ->
    DeepGEMM down -> weighted unpermute (sum of the top-k copies) -> all-reduce of the partial sums.
  - routing: the EP tables of all ranks, joined, so each expert gets the same tokens as in the EP run.

Projections (QKV, o_proj), norms, router and shared experts are left out, as in moe_ep.py.

  torchrun --nproc-per-node=4 ep/harness/moe_tp.py --model v4pro --grid epcheck --out DIR
"""
import dataclasses, json, os, random, sys, time
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import torch
import torch.distributed as dist

from shapes import SHAPES
from routing import make_tables
from nvml_sampler import Sampler
from moe_ep import parse, grid, ATTN_HEADS
from tp_kernels import scatter_rows, gather_sum

STAGES = ('attn', 'attn_ar', 'permute', 'experts', 'unpermute', 'moe_ar')
NE = len(STAGES) + 1


def joined_tables(shape, tokens, tp, kind, imb, layers, passes, seed):
    """The EP routing tables of all `tp` ranks, joined: tables[p][l] = (tokens*tp, topk)."""
    per = [make_tables(shape, tokens, tp, r, kind, imb, layers, passes, seed=seed) for r in range(tp)]
    return [[torch.cat([per[r][p][l] for r in range(tp)]) for l in range(layers)] for p in range(passes)]


class TPLayer:
    def __init__(self, shape, tshape, model, tokens, tp, bank, data, attn_backend, no_attn, align):
        import flashinfer
        from experts import cast_act
        self.shape, self.tshape, self.bank, self.align, self.tp = shape, tshape, bank, align, tp
        self.T = tokens * tp
        gen = torch.Generator(device='cuda').manual_seed(4321)        # same activations on all ranks (replicated)
        mk = (lambda s: torch.zeros(s, dtype=torch.bfloat16, device='cuda')) if data == 'zero' else \
             (lambda s: torch.randn(s, dtype=torch.bfloat16, device='cuda', generator=gen))
        self.no_attn = no_attn
        if not no_attn:
            hq, hkv, d = ATTN_HEADS[model]
            assert hq % tp == 0 and hkv % tp == 0, (hq, hkv, tp)
            hq, hkv = hq // tp, hkv // tp
            self.q, self.k, self.v = mk((self.T, hq, d)), mk((self.T, hkv, d)), mk((self.T, hkv, d))
            self.ws = torch.empty(512 << 20, dtype=torch.uint8, device='cuda')
            self.attn = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(self.ws, 'NHD', backend=attn_backend)
            # the same sequences as the EP run: tp sequences of `tokens` (one per EP rank)
            ind = torch.arange(0, self.T + 1, tokens, dtype=torch.int32, device='cuda')
            self.attn.plan(ind, ind, hq, hkv, d, causal=True, q_data_type=torch.bfloat16)
        H, k = shape.hidden, shape.topk
        self.h = mk((self.T, H))                                        # hidden states (all-reduce buffer)
        self.x = cast_act(mk((self.T, H)))                              # FP8 MoE input, as the EP dispatch input
        self.w = torch.full((self.T, k), 1.0 / k, dtype=torch.float, device='cuda')
        self.out = torch.empty((self.T, H), dtype=torch.bfloat16, device='cuda')
        m_max = self.T * k + shape.experts * align
        # Permuted-input buffers, reused by every layer; padding rows keep old values of the same data kind.
        self.xq = torch.zeros((m_max, H), dtype=torch.uint8, device='cuda')
        self.xs = torch.zeros((m_max, H // 128), dtype=torch.float, device='cuda')
        if data == 'urand':
            self.xq.copy_(self.x[0].view(torch.uint8).repeat(-(-m_max // self.T), 1)[:m_max])
            self.xs.fill_(1.0)
        self.ar = mk((self.T, H))
        self.rows_k = torch.arange(self.T * k, device='cuda')

    def permute(self, idx):
        """idx (T, k) -> (layout (m,), dest (T*k,) row of each token copy, m)."""
        a, E = self.align, self.shape.experts
        flat = idx.view(-1)
        counts = torch.bincount(flat, minlength=E)
        padded = (counts + a - 1) // a * a
        starts = torch.cumsum(padded, 0) - padded
        cstart = torch.cumsum(counts, 0) - counts
        order = torch.argsort(flat, stable=True)
        e_sorted = flat[order]
        dest_sorted = starts[e_sorted] + (self.rows_k - cstart[e_sorted])
        m = int(padded.sum().item())                                    # CPU sync, as DeepEP do_cpu_sync=True
        scatter_rows(self.x[0], self.x[1], order // self.shape.topk, dest_sorted, self.xq, self.xs)
        layout = torch.full((m,), -1, dtype=torch.int32, device='cuda')
        layout[dest_sorted] = e_sorted.int()
        dest = torch.empty_like(dest_sorted)
        dest[order] = dest_sorted
        return layout, dest, m

    def unpermute(self, y, dest):
        return gather_sum(y, dest.view(self.T, self.shape.topk), self.w, self.out)

    def forward(self, topk_idx, ev, mark=None):
        from experts import expert_layer
        mark = mark or (lambda k: None)
        ev[0].record(); mark(0)
        if not self.no_attn:
            self.attn.run(self.q, self.k, self.v)
        ev[1].record(); mark(1)
        # AVG, not SUM: self.h is replicated and reused by every layer, so a SUM multiplied it by tp each layer and
        # overflowed BF16 to Inf after ~64 layers (found by the 2026-11-26 audit). Same NCCL traffic and kernel.
        dist.all_reduce(self.h, op=dist.ReduceOp.AVG)
        ev[2].record(); mark(2)
        layout, dest, m = self.permute(topk_idx)
        ev[3].record(); mark(3)
        y = expert_layer((self.xq[:m].view(torch.float8_e4m3fn), self.xs[:m]), self.bank, layout)
        ev[4].record(); mark(4)
        out = self.unpermute(y, dest)
        ev[5].record(); mark(5)
        dist.all_reduce(out)
        ev[6].record(); mark(6)
        return out, m


def run_pass(L, tables_pass, n_layers, events, probe=None, pass_idx=0):
    out = []
    for l in range(n_layers):
        mk = (lambda k, b=(pass_idx * n_layers + l) * NE: probe.mark(b + k)) if probe is not None else None
        out.append(L.forward(tables_pass[l], events[l], mk)[1])
    return out


def stage_mhz(trace, marks, n_passes, n_layers):
    from probe import Probe
    out = np.full((n_passes, n_layers, NE - 1), np.nan, dtype=np.float32)
    for p in range(n_passes):
        for l in range(n_layers):
            b = (p * n_layers + l) * NE
            if b + NE - 1 >= len(marks):
                return out
            for k in range(NE - 1):
                out[p, l, k] = Probe.window_mhz(trace, marks[b + k], marks[b + k + 1])
    return out


def stage_ms(events, n_layers):
    return np.array([[events[l][i].elapsed_time(events[l][i + 1]) for i in range(NE - 1)] for l in range(n_layers)],
                    dtype=np.float32)


def check(L, tables, rank):
    """1) permute + unpermute with identity experts gives x back; 2) expert 0 GEMM against BF16."""
    from experts import gate_up, calc_diff

    def dq(x_fp8, sf):
        m = x_fp8.shape[0]
        return (x_fp8.float().view(m, -1, 128) * sf.float().reshape(m, -1).unsqueeze(2)).view(m, -1)

    idx = tables[0][0]
    layout, dest, m = L.permute(idx)
    xq = (L.xq[:m].view(torch.float8_e4m3fn), L.xs[:m])
    xr = dq(*xq)
    out = L.unpermute(xr.to(torch.bfloat16), dest).clone()
    x_bf = dq(*L.x)
    d_round = calc_diff(out, x_bf)
    counts = torch.bincount(idx.view(-1), minlength=L.shape.experts)
    layout_ok = bool(torch.equal(torch.bincount(layout[layout >= 0].long(), minlength=L.shape.experts), counts))
    rows0 = (layout == 0).nonzero().flatten()
    h = gate_up(xq, L.bank, layout)
    w13 = L.bank.w13
    n1, k1 = w13[0].shape[1], w13[0].shape[2]
    wdq = (w13[0][0].float().view(n1 // 128, 128, k1 // 128, 128) * w13[1][0].view(n1 // 128, 1, k1 // 128, 1)).view(n1, k1)
    d_gemm = calc_diff(h[rows0], xr[rows0] @ wdq.t())
    return {'rank': rank, 'm': m, 'roundtrip_diff': d_round, 'layout_counts_ok': layout_ok,
            'gemm_diff_expert0': d_gemm, 'expert0_rows': int(rows0.numel()), 'counts_head': counts[:4].tolist()}


def main():
    args = parse()
    rank, tp = int(os.environ['RANK']), int(os.environ['WORLD_SIZE'])
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    dist.init_process_group('nccl', device_id=torch.device('cuda', int(os.environ['LOCAL_RANK'])))
    from experts import ExpertBank, mk_alignment
    shape = SHAPES[args.model]
    assert shape.inter % (tp * 128) == 0, f'inter {shape.inter} does not split in {tp} x 128'
    tshape = dataclasses.replace(shape, inter=shape.inter // tp)
    n_layers = args.layers or shape.layers
    align = mk_alignment()
    os.makedirs(args.out, exist_ok=True)
    log = (lambda *a: print(f'[{time.strftime("%H:%M:%S")}]', *a, flush=True)) if rank == 0 else (lambda *a: None)

    t0 = time.time()
    banks = {d: ExpertBank(tshape, shape.experts, data=d, seed=100 + rank, wfmt=args.wfmt) for d in ('urand', 'zero')}
    log(f'model {args.model} tp{tp} experts {shape.experts} x inter {tshape.inter} tokens/pass {args.tokens * tp} '
        f'layers {n_layers} align {align} banks {time.time() - t0:.0f} s')
    Ls = {d: TPLayer(shape, tshape, args.model, args.tokens, tp, banks[d], d, args.attn_backend, args.no_attn, align)
          for d in ('urand', 'zero')}
    log(f'mem {torch.cuda.memory_allocated() / 2**30:.1f} GiB')
    probe = None
    if args.probe:
        from probe import Probe
        probe = Probe(max_marks=64 * n_layers * NE)

    if args.check:
        tabs = joined_tables(shape, args.tokens, tp, 'persistent', 1.5, 1, 1, args.seed)
        r = check(Ls['urand'], tabs, rank)
        allr = [None] * tp
        dist.all_gather_object(allr, r)
        log('check', json.dumps(allr))
        json.dump(allr, open(os.path.join(args.out, 'check.json'), 'w'), indent=1)
        dist.destroy_process_group(); return

    configs = [(s, i, rg, d, rep) for (s, i, rg) in grid(args) for d in ('urand', 'zero') for rep in range(args.repeats)]
    random.Random(args.seed).shuffle(configs)
    log(f'{len(configs)} runs')
    summ = open(os.path.join(args.out, 'runs.jsonl'), 'a') if rank == 0 else None
    n_tab_passes = 2
    tables_cache = {}
    warm = joined_tables(shape, args.tokens, tp, 'none', 1.0, min(n_layers, 2), 1, 999)
    for d in ('urand', 'zero'):
        ev = [[torch.cuda.Event(enable_timing=True) for _ in range(NE)] for _ in range(2)]
        run_pass(Ls[d], warm[0], min(n_layers, 2), ev)
    torch.cuda.synchronize(); dist.barrier()

    for ci, (skew, imb, regime, data, rep) in enumerate(configs):
        key = (skew, imb)
        if key not in tables_cache:
            tables_cache.clear()
            tables_cache[key] = joined_tables(shape, args.tokens, tp, skew, imb, n_layers, n_tab_passes, args.seed)
        tabs = tables_cache[key]
        L = Ls[data]
        events, starts, rows_all = [], [], []
        torch.cuda.synchronize(); dist.barrier()
        time.sleep(args.rest_s)
        with Sampler(0, max_s=args.stream_s + args.rest_s * (args.rested_passes + 1) + 30) as smp:
            if probe is not None:
                probe.start()
            p = 0
            t_end = time.time() + args.stream_s
            while True:
                if regime == 'rested' and p:
                    torch.cuda.current_stream().synchronize(); dist.barrier(); time.sleep(args.rest_s)  # no device sync: probe
                ev = [[torch.cuda.Event(enable_timing=True) for _ in range(NE)] for _ in range(n_layers)]
                starts.append(time.time())
                rows_all.append(run_pass(L, tabs[p % n_tab_passes], n_layers, ev, probe, p))
                events.append(ev)
                p += 1
                if regime == 'rested':
                    if p >= args.rested_passes:
                        break
                    continue
                stop = torch.tensor([1 if time.time() >= t_end else 0], device='cuda')
                dist.all_reduce(stop, op=dist.ReduceOp.MAX)
                if stop.item():
                    break
            torch.cuda.current_stream().synchronize()   # not a device sync: the probe may still spin
            ends = time.time()
            mhz = np.full((len(events), n_layers, NE - 1), np.nan, dtype=np.float32)
            if probe is not None:
                trace, marks, _ = probe.stop(len(events) * n_layers * NE)
                mhz = stage_mhz(trace, marks, len(events), n_layers)
        st = np.stack([stage_ms(ev, n_layers) for ev in events])            # (passes, layers, 6)
        pass_ms = np.array([ev[0][0].elapsed_time(ev[-1][NE - 1]) for ev in events], dtype=np.float32)
        name = f'c{ci:03d}_{skew}_{imb}_{regime}_{data}_r{rep}'
        np.savez_compressed(os.path.join(args.out, f'{name}_rank{rank}.npz'),
                            stage_ms=st, stages=np.array(STAGES), pass_ms=pass_ms, pass_start=np.array(starts),
                            t_end=ends, rows=np.array(rows_all), nvml=smp.result['samples'],
                            viol_ns=np.array(smp.result['viol_ns']), stage_mhz=mhz)
        viol_ms = (smp.result['viol_ns'][1] - smp.result['viol_ns'][0]) / 1e6
        busy = smp.result['samples']
        busy = busy[(busy[:, 0] >= starts[0]) & (busy[:, 0] <= ends)]
        med = lambda a: float(np.median(a[1:] if len(a) > 2 else a))
        mine = {'rank': rank, 'pass_ms_med': med(pass_ms),
                'stage_ms_med': {s: float(np.median(st[:, :, i].sum(1))) for i, s in enumerate(STAGES)},
                'experts_ms_med': float(np.median(st[:, :, 3].sum(1))), 'viol_ms': viol_ms,
                'sm_mhz_med': float(np.median(busy[:, 1])) if len(busy) else None,
                'power_w_med': float(np.median(busy[:, 2]) / 1e3) if len(busy) else None,
                'energy_j': float((busy[-1, 4] - busy[0, 4]) / 1e3) if len(busy) > 1 else None,
                'nvml_samples': int(len(busy)),
                'stage_mhz_med': {s: float(np.nanmedian(mhz[:, :, i])) for i, s in enumerate(STAGES)} if probe is not None else None}
        allm = [None] * tp
        dist.all_gather_object(allm, mine)
        if rank == 0:
            row = {'run': name, 'arm': 'tp', 'wfmt': args.wfmt, 'probe': args.probe, 'model': args.model, 'tp': tp, 'tokens': args.tokens, 'layers': n_layers,
                   'skew': skew, 'imb': imb, 'regime': regime, 'data': data, 'rep': rep, 'passes': len(pass_ms),
                   'wall_s': ends - starts[0], 'ranks': allm}
            summ.write(json.dumps(row) + '\n'); summ.flush()
            s0 = allm[0]['stage_ms_med']
            log(f'{ci + 1}/{len(configs)} {name}: passes {len(pass_ms)} pass ms {[round(a["pass_ms_med"], 1) for a in allm]} '
                f'stages r0 {{{", ".join(f"{k}: {v:.0f}" for k, v in s0.items())}}} MHz {[a["sm_mhz_med"] for a in allm]} '
                f'viol ms {[round(a["viol_ms"]) for a in allm]} nvml n {allm[0]["nvml_samples"]}')
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
