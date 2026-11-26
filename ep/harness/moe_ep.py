"""EP MoE prefill harness: attention -> DeepEP dispatch -> DeepGEMM expert GEMMs -> DeepEP combine, L layers.

Launch with torchrun, one process per GPU:
  torchrun --nproc-per-node=4 ep/harness/moe_ep.py --model v4pro --grid main --out DIR

For each config the harness runs both data modes (urand, zero) with the same routing tables and writes
one .npz per rank per run to DIR, plus DIR/runs.jsonl (rank 0) with one summary row per run.
See plans/ep_straggler.md for the question and the axes.
"""
import argparse, itertools, json, os, random, sys, time
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import torch
import torch.distributed as dist

from shapes import SHAPES
from routing import make_tables, rank_shares, straggler_of
from nvml_sampler import Sampler

STAGES = ('attn', 'dispatch', 'experts', 'combine')
ATTN_HEADS = {'v4pro': (64, 8, 128), 'v4flash': (32, 4, 128), 'qcnext': (32, 4, 128)}  # stand-in (hq, hkv, d); d=128 for the cute-dsl backend


def parse():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True, choices=sorted(SHAPES))
    p.add_argument('--grid', default='smoke', choices=['smoke', 'main', 'epcheck', 'single'])
    p.add_argument('--skew', default='persistent')
    p.add_argument('--imb', type=float, default=1.5)
    p.add_argument('--regimes', default='rested,stream')
    p.add_argument('--tokens', type=int, default=16384)
    p.add_argument('--layers', type=int, default=0, help='0 = the model layer count')
    p.add_argument('--repeats', type=int, default=1)
    p.add_argument('--stream-s', type=float, default=10.0)
    p.add_argument('--rest-s', type=float, default=2.0)
    p.add_argument('--rested-passes', type=int, default=3)
    p.add_argument('--attn-backend', default='cute-dsl')
    p.add_argument('--no-attn', action='store_true')
    p.add_argument('--check', action='store_true', help='check dispatch/GEMM/combine results, then exit')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--wfmt', default='fp8', choices=['fp8', 'fp4'], help='expert weight format (V4-Pro ships fp4)')
    p.add_argument('--probe', type=int, default=0, help='1: in-kernel SM clock probe + stage marks (perturbs the run slightly)')
    p.add_argument('--datas', default='urand,zero', help='data modes to run: urand, zero, real (real expert weights)')
    p.add_argument('--real-shard', default='', help='safetensors shard with one V4-Pro layer of routed experts (for data real)')
    p.add_argument('--real-layer', type=int, default=10)
    p.add_argument('--out', required=True)
    return p.parse_args()


def grid(args):
    """List of (skew, imbalance, regime) configs."""
    regimes = args.regimes.split(',')
    if args.grid == 'single':
        return [(args.skew, args.imb, r) for r in regimes]
    if args.grid == 'smoke':
        return [('none', 1.0, r) for r in regimes] + [('persistent', 1.5, r) for r in regimes]
    if args.grid == 'epcheck':
        return [(s, i, r) for (s, i) in [('none', 1.0), ('persistent', 1.5)] for r in regimes]
    skews = [('none', 1.0)] + [(s, i) for s in ('persistent', 'rotating') for i in (1.2, 1.5, 2.0)]
    return [(s, i, r) for (s, i) in skews for r in regimes]


class Layer:
    """One MoE layer on this rank. Weights are shared by all layers (the GEMM inputs are GB-sized, so L2 reuse is nil)."""

    def __init__(self, shape, model, tokens, ep_buffer, bank, data, attn_backend, no_attn, align):
        import flashinfer
        self.shape, self.tokens, self.buf, self.bank, self.align = shape, tokens, ep_buffer, bank, align
        gen = torch.Generator(device='cuda').manual_seed(1234 + dist.get_rank())
        mk = (lambda s: torch.zeros(s, dtype=torch.bfloat16, device='cuda')) if data == 'zero' else \
             (lambda s: torch.randn(s, dtype=torch.bfloat16, device='cuda', generator=gen))
        self.no_attn = no_attn
        if not no_attn:
            hq, hkv, d = ATTN_HEADS[model]
            self.q, self.k, self.v = mk((tokens, hq, d)), mk((tokens, hkv, d)), mk((tokens, hkv, d))
            self.ws = torch.empty(512 << 20, dtype=torch.uint8, device='cuda')
            self.attn = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(self.ws, 'NHD', backend=attn_backend)
            ind = torch.tensor([0, tokens], dtype=torch.int32, device='cuda')
            self.attn.plan(ind, ind, hq, hkv, d, causal=True, q_data_type=torch.bfloat16)
        from experts import cast_act
        self.x = cast_act(mk((tokens, shape.hidden)))          # FP8 dispatch input, 1x128 UE8M0 scales (SM100 recipe)
        self.w = torch.full((tokens, shape.topk), 1.0 / shape.topk, dtype=torch.float, device='cuda')
        self.num_sms = ep_buffer.get_theoretical_num_sms(shape.experts, shape.topk)

    def forward(self, topk_idx, ev, mark=None):
        """ev: 5 CUDA events recorded at the stage edges; mark(k): optional probe mark at edge k.
        Returns (combined, received token rows)."""
        from experts import expert_layer
        mark = mark or (lambda k: None)
        ev[0].record(); mark(0)
        if not self.no_attn:
            self.attn.run(self.q, self.k, self.v)
        ev[1].record(); mark(1)
        recv_x, _, recv_w, handle, _ = self.buf.dispatch(
            self.x, topk_idx=topk_idx, topk_weights=self.w, num_experts=self.shape.experts,
            num_max_tokens_per_rank=self.tokens, expert_alignment=self.align, num_sms=self.num_sms,
            do_cpu_sync=True, do_expand=True, do_zero_padding=True, use_tma_aligned_col_major_sf=False)
        ev[2].record(); mark(2)
        from experts import psum_to_row_layout
        lay = psum_to_row_layout(handle.psum_num_recv_tokens_per_expert, recv_x[0].shape[0], self.align)
        y = expert_layer(recv_x, self.bank, lay)
        y.mul_(recv_w.unsqueeze(1).to(y.dtype))
        ev[3].record(); mark(3)
        out, _, _ = self.buf.combine(y, handle=handle)
        ev[4].record(); mark(4)
        return out, int(recv_x[0].shape[0]), handle


def run_pass(layers_obj, tables_pass, n_layers, events, probe=None, pass_idx=0):
    rows = []
    for l in range(n_layers):
        mk = (lambda k, b=(pass_idx * n_layers + l) * 5: probe.mark(b + k)) if probe is not None else None
        _, r, _ = layers_obj.forward(tables_pass[l], events[l], mk)
        rows.append(r)
    return rows


def stage_mhz(probe_cls, trace, marks, n_passes, n_layers):
    """(passes, layers, 4) mean SM clock in each stage window, from the probe trace and the stage marks."""
    out = np.full((n_passes, n_layers, 4), np.nan, dtype=np.float32)
    for p in range(n_passes):
        for l in range(n_layers):
            b = (p * n_layers + l) * 5
            if b + 4 >= len(marks):
                return out
            for k in range(4):
                out[p, l, k] = probe_cls.window_mhz(trace, marks[b + k], marks[b + k + 1])
    return out


def stage_ms(events, n_layers):
    return np.array([[events[l][i].elapsed_time(events[l][i + 1]) for i in range(4)] for l in range(n_layers)], dtype=np.float32)


def check(args, shape, layer, tables, rank, ep):
    """Dispatch/combine round trip and the expert GEMM of one received expert against BF16 references."""
    from experts import gate_up, calc_diff

    def dq(x_fp8, sf):  # (m, k) fp8 with (m, k/128) scales in any memory layout -> float
        m = x_fp8.shape[0]
        return (x_fp8.float().view(m, -1, 128) * sf.float().reshape(m, -1).unsqueeze(2)).view(m, -1)

    idx = tables[0][0]
    recv_x, _, recv_w, handle, _ = layer.buf.dispatch(
        layer.x, topk_idx=idx, topk_weights=layer.w, num_experts=shape.experts, num_max_tokens_per_rank=layer.tokens,
        expert_alignment=layer.align, num_sms=layer.num_sms, do_cpu_sync=True, do_expand=True, do_zero_padding=True,
        use_tma_aligned_col_major_sf=False)
    # 1) identity experts: combine(x_recv * w) must give x * sum(w) = x on the source rank
    print(f'rank {rank} recv_x {tuple(recv_x[0].shape)} sf {tuple(recv_x[1].shape)} stride {recv_x[1].stride()} '
          f'w {tuple(recv_w.shape)} psum {handle.psum_num_recv_tokens_per_expert.dtype} {handle.psum_num_recv_tokens_per_expert[:4].tolist()}', flush=True)
    xr = dq(recv_x[0], recv_x[1])
    y = (xr * recv_w.float().unsqueeze(1)).to(torch.bfloat16)
    out, _, _ = layer.buf.combine(y, handle=handle)
    x_bf = dq(layer.x[0], layer.x[1])
    d_round = calc_diff(out, x_bf)
    # 2) expert 0 GEMM on the received rows against a BF16 reference of the dequantized inputs
    from experts import psum_to_row_layout
    psum = handle.psum_num_recv_tokens_per_expert
    n0 = int(psum[0].item())
    lay = psum_to_row_layout(psum, recv_x[0].shape[0], layer.align)
    h = gate_up(recv_x, layer.bank, lay)
    w13 = layer.bank.w13
    wdq = (w13[0][0].float().view(w13[0].shape[1] // 128, 128, -1, 128) * w13[1][0].view(w13[0].shape[1] // 128, 1, -1, 1)).view(w13[0].shape[1], -1)
    ref = xr[:n0] @ wdq.t()
    d_gemm = calc_diff(h[:n0], ref) if n0 else 0.0
    loads = handle.num_recv_tokens_per_expert_list
    return {'rank': rank, 'roundtrip_diff': d_round, 'gemm_diff_expert0': d_gemm, 'expert0_rows': n0,
            'recv_rows': int(recv_x[0].shape[0]), 'recv_per_expert_head': loads[:4]}


def main():
    args = parse()
    rank, ep = int(os.environ['RANK']), int(os.environ['WORLD_SIZE'])
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    dist.init_process_group('nccl', device_id=torch.device('cuda', int(os.environ['LOCAL_RANK'])))
    group = dist.group.WORLD
    import deep_ep
    from experts import ExpertBank, mk_alignment
    shape = SHAPES[args.model]
    n_layers = args.layers or shape.layers
    align = mk_alignment()
    os.makedirs(args.out, exist_ok=True)
    log = (lambda *a: print(f'[{time.strftime("%H:%M:%S")}]', *a, flush=True)) if rank == 0 else (lambda *a: None)

    buf = deep_ep.EPBuffer(group, num_max_tokens_per_rank=args.tokens, hidden=shape.hidden, num_topk=shape.topk,
                           use_fp8_dispatch=True, explicitly_destroy=True)
    nl = shape.local_experts(ep)
    t0 = time.time()
    datas = args.datas.split(',')
    real = None
    if 'real' in datas:
        from real_weights import loader
        real = loader(args.real_shard, args.real_layer, shape, rank * nl, nl, args.wfmt)
    banks = {d: ExpertBank(shape, nl, data=d, seed=100 + rank, wfmt=args.wfmt, real=real if d == 'real' else None)
             for d in datas}
    log(f'model {args.model} ep{ep} local experts {nl} tokens/rank {args.tokens} layers {n_layers} align {align} '
        f'banks {time.time() - t0:.0f} s, mem {torch.cuda.memory_allocated() / 2**30:.1f} GiB')
    # activations and attention inputs: random for urand and real (real weights, random activations), zero for zero
    layer_objs = {d: Layer(shape, args.model, args.tokens, buf, banks[d], 'zero' if d == 'zero' else 'urand',
                           args.attn_backend, args.no_attn, align) for d in datas}
    probe = None
    if args.probe:
        from probe import Probe
        probe = Probe(max_marks=64 * n_layers * 5)

    if args.check:
        tabs = make_tables(shape, args.tokens, ep, rank, 'persistent', 1.5, 1, 1, seed=args.seed)
        r = check(args, shape, layer_objs['urand'], tabs, rank, ep)
        allr = [None] * ep
        dist.all_gather_object(allr, r)
        log('check', json.dumps(allr))
        json.dump(allr, open(os.path.join(args.out, 'check.json'), 'w'), indent=1)
        buf.destroy(); dist.destroy_process_group(); return

    configs = [(s, i, rg, d, rep) for (s, i, rg) in grid(args) for d in datas for rep in range(args.repeats)]
    random.Random(args.seed).shuffle(configs)
    log(f'{len(configs)} runs')
    summ = open(os.path.join(args.out, 'runs.jsonl'), 'a') if rank == 0 else None
    n_tab_passes = 2
    tables_cache = {}
    # warm-up: JIT compile every kernel shape path once
    warm = make_tables(shape, args.tokens, ep, rank, 'none', 1.0, min(n_layers, 2), 1, seed=999)
    for d in datas:
        ev = [[torch.cuda.Event(enable_timing=True) for _ in range(5)] for _ in range(2)]
        run_pass(layer_objs[d], warm[0], min(n_layers, 2), ev)
    torch.cuda.synchronize(); dist.barrier()

    for ci, (skew, imb, regime, data, rep) in enumerate(configs):
        key = (skew, imb)
        if key not in tables_cache:
            tables_cache.clear()
            tables_cache[key] = make_tables(shape, args.tokens, ep, rank, skew, imb, n_layers, n_tab_passes, seed=args.seed)
        tabs = tables_cache[key]
        L = layer_objs[data]
        events, starts, rows_all = [], [], []
        torch.cuda.synchronize(); dist.barrier()
        time.sleep(args.rest_s)
        with Sampler(0, max_s=args.stream_s + args.rest_s * (args.rested_passes + 1) + 30) as smp:
            if probe is not None:
                probe.start()
            if regime == 'rested':
                for p in range(args.rested_passes):
                    if p:
                        torch.cuda.current_stream().synchronize(); dist.barrier(); time.sleep(args.rest_s)  # no device sync: probe
                    ev = [[torch.cuda.Event(enable_timing=True) for _ in range(5)] for _ in range(n_layers)]
                    starts.append(time.time())
                    rows_all.append(run_pass(L, tabs[p % n_tab_passes], n_layers, ev, probe, p))
                    events.append(ev)
            else:
                t_end = time.time() + args.stream_s
                p = 0
                while True:
                    ev = [[torch.cuda.Event(enable_timing=True) for _ in range(5)] for _ in range(n_layers)]
                    starts.append(time.time())
                    rows_all.append(run_pass(L, tabs[p % n_tab_passes], n_layers, ev, probe, p))
                    events.append(ev)
                    p += 1
                    # all ranks stop after the same pass count
                    stop = torch.tensor([1 if time.time() >= t_end else 0], device='cuda')
                    dist.all_reduce(stop, op=dist.ReduceOp.MAX)
                    if stop.item():
                        break
            torch.cuda.current_stream().synchronize()   # not a device sync: the probe kernel may still spin
            ends = time.time()
            mhz = np.full((len(events), n_layers, 4), np.nan, dtype=np.float32)
            probe_sm = -1
            if probe is not None:
                from probe import Probe
                trace, marks, probe_sm = probe.stop(len(events) * n_layers * 5)
                mhz = stage_mhz(Probe, trace, marks, len(events), n_layers)
        st = np.stack([stage_ms(ev, n_layers) for ev in events])           # (passes, layers, 4)
        pass_ms = np.array([ev[0][0].elapsed_time(ev[-1][4]) for ev in events], dtype=np.float32)
        shares = [rank_shares(ep, imb, straggler_of(skew, l, 0, ep))[rank] for l in range(n_layers)]
        name = f'c{ci:03d}_{skew}_{imb}_{regime}_{data}_r{rep}'
        np.savez_compressed(os.path.join(args.out, f'{name}_rank{rank}.npz'),
                            stage_ms=st, pass_ms=pass_ms, pass_start=np.array(starts), t_end=ends,
                            recv_rows=np.array(rows_all), nvml=smp.result['samples'],
                            viol_ns=np.array(smp.result['viol_ns']), share_pass0=np.array(shares), stage_mhz=mhz,
                            probe_sm=probe_sm)
        # summary over ranks
        viol_ms = (smp.result['viol_ns'][1] - smp.result['viol_ns'][0]) / 1e6
        busy = smp.result['samples']
        busy = busy[(busy[:, 0] >= starts[0]) & (busy[:, 0] <= ends)]
        mine = {'rank': rank, 'pass_ms_med': float(np.median(pass_ms[1:] if len(pass_ms) > 2 else pass_ms)),
                'experts_ms_med': float(np.median(st[:, :, 2].sum(1))), 'viol_ms': viol_ms,
                'sm_mhz_med': float(np.median(busy[:, 1])) if len(busy) else None,
                'power_w_med': float(np.median(busy[:, 2]) / 1e3) if len(busy) else None,
                'energy_j': float((busy[-1, 4] - busy[0, 4]) / 1e3) if len(busy) > 1 else None,
                'recv_rows_mean': float(np.mean(rows_all)),
                'experts_mhz_med': float(np.nanmedian(mhz[:, :, 2])) if probe is not None else None,
                'layer0_experts_mhz': float(np.nanmedian(mhz[:, 0, 2])) if probe is not None else None,
                'experts_ms_layer0': float(np.median(st[:, 0, 2]))}
        allm = [None] * ep
        dist.all_gather_object(allm, mine)
        if rank == 0:
            row = {'run': name, 'model': args.model, 'ep': ep, 'wfmt': args.wfmt, 'probe': args.probe, 'tokens': args.tokens, 'layers': n_layers, 'skew': skew,
                   'imb': imb, 'regime': regime, 'data': data, 'rep': rep, 'passes': len(pass_ms),
                   'wall_s': ends - starts[0], 'ranks': allm}
            summ.write(json.dumps(row) + '\n'); summ.flush()
            log(f'{ci + 1}/{len(configs)} {name}: passes {len(pass_ms)} pass ms {[round(a["pass_ms_med"], 1) for a in allm]} '
                f'experts ms {[round(a["experts_ms_med"], 1) for a in allm]} MHz {[a["sm_mhz_med"] for a in allm]} '
                f'viol ms {[round(a["viol_ms"]) for a in allm]} probe experts MHz {[a["experts_mhz_med"] for a in allm]}')
    buf.destroy()
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
