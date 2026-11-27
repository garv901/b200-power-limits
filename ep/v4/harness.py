"""Production-like DeepSeek-V4-Pro prefill pass on 8 GPUs under the 1000 W cap: EP8 (data-parallel attention) vs TP8.

  torchrun --nproc-per-node 8 ep/v4/harness.py --mode ep --moe G1 --trace /work/trace --ckpt /dev/shm/hf --out DIR
  torchrun --nproc-per-node 8 ep/v4/harness.py --mode tp --moe TPF ...

One layer = V4Attention (ep/v4/attn, SGLang SM100 kernels) [TP: + NCCL all-reduce] -> MoE (ep/v4/moe: router + routed
experts + shared expert) [TP: + all-reduce]. A pass = 61 layers. No residual / hyper-connection / norms between the two
sub-blocks (each layer's inputs come from the trace). Data modes:
  real : real weights of every layer, real captured inputs (attn_in, moe_in)
  urand: random codes with real scales (one reference layer per compress ratio, reused), random inputs with the RMS of
         the captured inputs
  zero : zero weights and zero inputs
Every mode replays the captured MoE top-k and indexer top-k (PLAN.md zero-data rule). Per run: CUDA events at the stage
edges of every layer, NVML sampler, optional in-kernel clock probe; hashes of the replayed choices are logged.
"""
import argparse, hashlib, json, os, random, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, 'attn'), os.path.join(HERE, 'moe'), os.path.join(HERE, '..', 'harness')]
import numpy as np
import torch
import torch.distributed as dist

STAGES = ('a_proj', 'a_idx', 'a_attn', 'a_o', 'a_ar', 'm_router', 'm_experts', 'm_ar')
NE = len(STAGES) + 1


def parse():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['ep', 'tp'], required=True)
    p.add_argument('--moe', default='G1', help='EP: G1 | M | G2; TP: TPF')
    p.add_argument('--trace', required=True)
    p.add_argument('--ckpt', required=True)
    p.add_argument('--layers', type=int, default=61)
    p.add_argument('--datas', default='real,zero')
    p.add_argument('--regimes', default='stream')
    p.add_argument('--stream-s', type=float, default=10.0)
    p.add_argument('--rest-s', type=float, default=3.0)
    p.add_argument('--rested-passes', type=int, default=2)
    p.add_argument('--repeats', type=int, default=2)
    p.add_argument('--input-layers', type=int, default=4, help='distinct captured hidden-state layers kept on GPU (cycled)')
    p.add_argument('--weight-layers', type=int, default=16,
                   help='distinct real-weight layers on GPU; layer l uses the nearest one with the same compress ratio '
                        '(routing / indexer replay stay per layer). Memory: TP8 cannot hold 61 layers plus its workspace.')
    p.add_argument('--no-replay', action='store_true', help='demo only: live router / indexer choices (what naive zero data does)')
    p.add_argument('--profile-runs', type=int, default=0,
                   help='per data mode: stream 6 s to reach steady state, then profile one pass (torch.profiler, CUPTI) and '
                        'report GPU kernel busy time (union of kernel intervals) vs wall time, i.e. how much of the pass is '
                        'GPU idle waiting for the CPU')
    p.add_argument('--probe', type=int, default=0, help='1: probe on in every run')
    p.add_argument('--probe-runs', type=int, default=0, help='after the timed runs, this many extra runs per data mode with the probe on')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', required=True)
    return p.parse_args()


def h8(t):
    return hashlib.md5(t.detach().contiguous().cpu().numpy().tobytes()).hexdigest()[:10]


def main():
    a = parse()
    rank, N = int(os.environ['RANK']), int(os.environ['WORLD_SIZE'])
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    dist.init_process_group('nccl', device_id=torch.device('cuda', int(os.environ['LOCAL_RANK'])))
    g = dist.group.WORLD
    log = (lambda *s: print(f'[{time.strftime("%H:%M:%S")}]', *s, flush=True)) if rank == 0 else (lambda *s: None)
    import v4attn as A
    import v4moe as V
    from nvml_sampler import Sampler
    os.makedirs(a.out, exist_ok=True)
    meta = json.load(open(os.path.join(a.trace, 'meta.json')))
    S, P = meta['seq_len'], meta['n_seqs']
    assert P == N, (P, N)
    tp = a.mode == 'tp'
    tok = slice(0, S * P) if tp else slice(rank * S, (rank + 1) * S)
    # One forward = one 16384-token chunk (SGLang's B200 chunked_prefill_size): EP/DP ranks each run their own prompt;
    # TP ranks all run the same chunk, so TP covers the 8 prompts as 8 chunks of 61 layers each (same total work).
    seq_lens = [S]
    T = S * (P if tp else 1)
    NC = P if tp else 1
    items = [(c, l) for c in range(NC) for l in range(a.layers)]
    NI = len(items)
    datas = a.datas.split(',')
    Ls = list(range(a.layers))
    ratios = A.COMPRESS_RATIOS
    token_ids = torch.load(os.path.join(a.trace, 'token_ids.pt'))[tok].cuda()
    ck = V.Ckpt(a.ckpt)
    t0 = time.time()

    # ---- trace: replayed choices for every layer, hidden states for a few layers (cycled)
    ids, ws, idx, xin = {}, {}, {}, {}
    in_layers = sorted(set(int(round(x)) for x in np.linspace(0, a.layers - 1, a.input_layers)))
    for l in Ls:
        d = torch.load(os.path.join(a.trace, f'L{l:02d}.pt'), mmap=True)
        ids[l] = d['topk_idx'][tok].to(torch.int64).cuda()
        ws[l] = d['topk_w'][tok].float().cuda()
        if 'idx_topk' in d and d['idx_topk'] is not None:
            idx[l] = d['idx_topk'][tok].to(torch.int16).cuda()      # < 4096 compressed positions: int16 on GPU
        if l in in_layers:
            xin[l] = (d['attn_in'][tok].cuda(), d['moe_in'][tok].cuda())
        del d
    src = {l: min(in_layers, key=lambda j: abs(j - l)) for l in Ls}
    rms = {l: (float(xin[l][0].float().pow(2).mean().sqrt()), float(xin[l][1].float().pow(2).mean().sqrt())) for l in in_layers}
    log(f'mode {a.mode} moe {a.moe} ranks {N} tokens/rank {T} layers {a.layers} input layers {in_layers} '
        f'trace load {time.time() - t0:.0f} s, mem {torch.cuda.memory_allocated() / 2**30:.1f} GiB')

    # ---- inputs per data mode
    def inputs(data, l):
        if data == 'real':
            return xin[src[l]]
        if data == 'zero':
            # allocate once (2026-11-27 fix: getattr(..., torch.zeros(...)) built and zero-filled a new T x H tensor on
            # every call, i.e. a 1.9 GB memset per TP layer-chunk outside the stage marks, slowing only the zero runs)
            if not hasattr(inputs, 'zero'):
                inputs.zero = torch.zeros(T, V.H, dtype=torch.bfloat16, device='cuda')
            return inputs.zero, inputs.zero
        if not hasattr(inputs, 'ur'):
            gen = torch.Generator(device='cuda'); gen.manual_seed(77 + rank)
            inputs.ur = {j: tuple((torch.randn(T, V.H, device='cuda', generator=gen) * rms[j][k]).to(torch.bfloat16) for k in (0, 1))
                         for j in in_layers}
        return inputs.ur[src[l]]

    # ---- modules
    El = V.E // N
    e0, e1 = (0, V.E) if tp else (rank * El, (rank + 1) * El)
    i0, i1 = (rank * V.I // N, (rank + 1) * V.I // N) if tp else (0, V.I)
    tp_rank, tp_size = (rank, N) if tp else (0, 1)
    att, moe = {d: {} for d in datas}, {d: {} for d in datas}
    # synthetic (urand/zero) modules come from one non-hash layer per compress ratio; the ROUTER used in every mode is the
    # real-mode router of the layer's weight source (2026-11-27 fix, found by the GPT audit: refs were layers 0 and 2, i.e.
    # hash-routed layers, so zero runs did a tid2eid gather instead of the real top-6 and the m_router stage was 4x shorter)
    ref = {4: next(l for l in Ls if ratios[l] == 4 and l >= V.N_HASH), 128: next(l for l in Ls if ratios[l] == 128 and l >= V.N_HASH)}
    wl = {}
    groups = {}
    for l in Ls:
        groups.setdefault((ratios[l], l < V.N_HASH), []).append(l)
    for (rr, hsh), cand in groups.items():
        k = max(1, round(a.weight_layers * len(cand) / len(Ls))) if not hsh else len(cand)
        chosen = [cand[int(round(i))] for i in np.linspace(0, len(cand) - 1, min(k, len(cand)))]
        for l in cand:
            wl[l] = min(chosen, key=lambda j: abs(j - l))
    wsrc = wl
    log(f'real-weight layers: {sorted(set(wl.values()))}')
    for l in Ls:
        need_real = 'real' in datas and wl[l] == l
        need_syn = [d for d in datas if d != 'real'] if l in ref.values() else []
        if not need_real and not need_syn:
            continue
        W = A.load_attn_weights(a.ckpt, l)
        rb = V.load_routed(ck, l, e0, e1, i0, i1)
        sw = V.load_shared(ck, l, i0, i1)
        gate = V.load_gate(ck, l)
        for d in (['real'] if need_real else []) + need_syn:
            att[d][l] = A.V4Attention(l, W, tp_rank=tp_rank, tp_size=tp_size, data=d, seed=a.seed)
            att[d][l].keep_live_choice = False
            moe[d][l] = V.MoE('G1' if a.moe == 'G1L' else a.moe, l, V.variant(rb, d, seed=l), V.variant(sw, d, seed=l), gate, g, rank, N, S, tp=tp_size)
        del W, rb, sw
        torch.cuda.empty_cache()
        if l % 10 == 0:
            log(f'built layer {l}, mem {torch.cuda.memory_allocated() / 2**30:.1f} GiB, {time.time() - t0:.0f} s')
    def pick(d, l):
        if d == 'real':
            return att[d][wsrc[l]], moe[d][wsrc[l]]
        return att[d][ref[ratios[l]]], moe[d][ref[ratios[l]]]

    def router_of(l):
        return moe['real'][wsrc[l]].router if 'real' in moe and wsrc[l] in moe['real'] else pick(datas[0], l)[1].router
    log(f'modules built {time.time() - t0:.0f} s, mem {torch.cuda.memory_allocated() / 2**30:.1f} GiB '
        f'(max {torch.cuda.max_memory_allocated() / 2**30:.1f})')

    probe = None
    if a.probe or a.probe_runs:
        from probe import Probe
        probe = Probe(max_marks=64 * NI * NE)

    # MoE.forward marks: mark(0) at start (we map to edge 5), mark(1) router end (6), mark(2) experts end (7)
    cur = {'probe': False}

    def run_pass(d, events, p):
        for i, (c, l) in enumerate(items):
            cs = slice(c * S, (c + 1) * S)
            ev = events[i]
            base = (p * NI + i) * NE
            mk = (lambda j, b=base: probe.mark(b + j)) if cur['probe'] else (lambda j: None)
            at, mo = pick(d, l)
            xa, xm = inputs(d, l)
            xa, xm = xa[cs], xm[cs]
            rp = idx[l][cs].to(torch.int32) if (l in idx and not a.no_replay) else None
            ev[0].record(); mk(0)
            cnt = [1]

            def amark(j):
                if j:
                    ev[cnt[0]].record(); mk(cnt[0]); cnt[0] += 1
            ya = at.forward(xa, seq_lens, idx_topk=rp, mark=amark)                  # edges 1..4
            if tp:
                dist.all_reduce(ya, group=g)
            ev[5].record(); mk(5)                                                    # edge 5: after a_ar
            cnt[0] = 6

            def mmark(j):
                if j:
                    ev[cnt[0]].record(); mk(cnt[0]); cnt[0] += 1
            rx = xin[src[l]][1][cs] if (d == 'zero' and not a.no_replay) else None
            ym = mo.forward(xm, token_ids[cs], None if a.no_replay else ids[l][cs], None if a.no_replay else ws[l][cs], mark=mmark,
                            router_x=rx, router=router_of(l))                  # edges 6, 7
            if tp:
                dist.all_reduce(ym, group=g)
            ev[8].record(); mk(8)                                                    # edge 8: after m_ar

    def run_pass_tbo(d, events, p):
        """Full-layer two-batch overlap (SGLang TBO for DeepSeek prefill), EP8 + DeepEP/DeepGEMM (MoE objects of path G1).
        Each rank's prompt is split into micro-batches A (tokens 0..S/2) and B (S/2..S); B's attention is the extend of a
        chunked prefill (reads A's KV). Compute-stream order per layer:
          [wait combine_A(l-1)] attn_A -> router/quant_A -> dispatch_A (async, comm stream)
          [wait combine_B(l-1)] attn_B (overlaps dispatch_A) -> router/quant_B -> dispatch_B (async)
          [wait dispatch_A] experts_A + shared_A (overlap dispatch_B) -> combine_A (async)
          [wait dispatch_B] experts_B + shared_B (overlap combine_A) -> combine_B (async; overlaps the next layer's attn_A)
        The layer inputs come from the trace, so the cross-layer waits are explicit (as the data dependency would be).
        Expert GEMMs run on 148 - DeepEP comm SMs while a transfer is in flight.
        Events per layer: 0 start, 1 after attn_A, 2 after attn_B, 3 after experts_A, 4 after experts_B (issue order), 5-8 = 4."""
        import deep_gemm
        h = S // 2
        A, B = slice(0, h), slice(h, S)
        pend = {'A': None, 'B': None}
        for i, (c, l) in enumerate(items):
            ev = events[i]
            at, mo = pick(d, l)
            xa, xm = inputs(d, l)
            rp = idx[l].to(torch.int32) if l in idx else None
            ep_ = V.MoE.ep_buffer(g, S)
            if not hasattr(mo, 'comm_sms'):
                try:
                    mo.comm_sms = int(ep_.get_theoretical_num_sms(V.E, V.K))
                except Exception:
                    mo.comm_sms = 24
            rx = xin[src[l]][1] if d == 'zero' else None
            ev[0].record()
            half = {}
            for nm, sl in (('A', A), ('B', B)):
                if pend[nm] is not None:
                    pend[nm][0].current_stream_wait()                  # combine of this half in layer l-1
                    pend[nm] = None                                    # (also releases the tensors it was reading)
                ya = at.forward(xa[sl], seq_lens, idx_topk=None if rp is None else rp[sl], chunk=(sl.start, sl.stop))
                ev[1 if nm == 'A' else 2].record()
                ids_, w_ = router_of(l)(xm[sl] if rx is None else rx[sl], token_ids[sl], ids[l][sl], ws[l][sl])
                xq, xs, ii, ww = mo._g1_quant(xm[sl], ids_, w_)
                r, _, rw, hd, evd = mo._g1_dispatch(xq, xs, ii, ww, async_with_compute_stream=True, allocate_on_comm_stream=True)
                half[nm] = (r, rw, hd, evd, sl)
            old = deep_gemm.get_num_sms(); gsm = old - mo.comm_sms; deep_gemm.set_num_sms(gsm - gsm % 2)
            try:
                outs = {}
                for nm in ('A', 'B'):
                    r, rw, hd, evd, sl = half[nm]
                    evd.current_stream_wait()
                    y = mo._g1_expert(r, rw, hd)
                    sh = mo.shared(xm[sl])
                    o, _, evc = ep_.combine(y, handle=hd, async_with_compute_stream=True, allocate_on_comm_stream=True)
                    pend[nm] = (evc, y, r, rw, hd, o)                  # keep inputs alive until the async combine is done
                    outs[nm] = (o, sh)
                    ev[3 if nm == 'A' else 4].record()
            finally:
                deep_gemm.set_num_sms(old)
            for k in (5, 6, 7, 8):
                ev[k].record()
        for nm in ('A', 'B'):                                          # drain the last layer's combines
            if pend[nm] is not None:
                pend[nm][0].current_stream_wait()

    if a.moe == 'G1L':
        assert not tp and S % 2 == 0
        run_pass = run_pass_tbo

    # warm-up: every data mode, every distinct module once (JIT, autotune)
    for d in datas:
        ev = [[torch.cuda.Event(enable_timing=True) for _ in range(NE)] for _ in range(NI)]
        run_pass(d, ev, 0)
    torch.cuda.synchronize(); dist.barrier()
    log(f'warm-up done {time.time() - t0:.0f} s')

    # replay hashes (identical in every mode by construction; logged for the record)
    hz = {l: (h8(torch.bincount(ids[l].flatten(), minlength=V.E)), h8(idx[l]) if l in idx else '-') for l in (Ls[0], Ls[len(Ls) // 2], Ls[-1])}
    log(f'replay hashes (rank {rank}): {hz}')

    configs = [(rg, d, r, bool(a.probe)) for rg in a.regimes.split(',') for d in datas for r in range(a.repeats)]
    random.Random(a.seed + 11).shuffle(configs)
    configs += [('stream', d, 100 + r, True) for r in range(a.probe_runs) for d in datas]
    log(f'mem after warm-up {torch.cuda.memory_allocated() / 2**30:.1f} GiB (max {torch.cuda.max_memory_allocated() / 2**30:.1f}); {len(configs)} runs')
    summ = open(os.path.join(a.out, 'runs.jsonl'), 'a') if rank == 0 else None
    for ci, (regime, d, rep, use_probe) in enumerate(configs):
        torch.cuda.synchronize(); dist.barrier()
        time.sleep(a.rest_s)
        events, starts = [], []
        with Sampler(torch.cuda.current_device(), max_s=a.stream_s + a.rest_s * (a.rested_passes + 1) + 120) as smp:
            cur['probe'] = use_probe
            if use_probe:
                probe.start()
            p, t_end = 0, time.time() + a.stream_s
            while True:
                if regime == 'rested' and p:
                    torch.cuda.current_stream().synchronize(); dist.barrier(); time.sleep(a.rest_s)
                ev = [[torch.cuda.Event(enable_timing=True) for _ in range(NE)] for _ in range(NI)]
                starts.append(time.time())
                run_pass(d, ev, p)
                events.append(ev); p += 1
                if regime == 'rested':
                    if p >= a.rested_passes:
                        break
                    continue
                stop = torch.tensor([1 if time.time() >= t_end else 0], device='cuda')
                dist.all_reduce(stop)
                if stop.item():
                    break
            torch.cuda.current_stream().synchronize()
            ends = time.time()
            mhz = np.full((len(events), NI, NE - 1), np.nan, dtype=np.float32)
            if use_probe:
                from probe import Probe
                trace, marks, _ = probe.stop(len(events) * NI * NE)
                for pp in range(len(events)):
                    for l in range(NI):
                        b = (pp * NI + l) * NE
                        if b + NE - 1 < len(marks):
                            for s in range(NE - 1):
                                mhz[pp, l, s] = Probe.window_mhz(trace, marks[b + s], marks[b + s + 1])
        st = np.array([[[ev[l][s].elapsed_time(ev[l][s + 1]) for s in range(NE - 1)] for l in range(NI)] for ev in events],
                      dtype=np.float32)
        pass_ms = np.array([ev[0][0].elapsed_time(ev[-1][NE - 1]) for ev in events], dtype=np.float32)
        name = f'c{ci:03d}_{regime}_{d}_r{rep}' + ('_probe' if use_probe else '')
        np.savez_compressed(os.path.join(a.out, f'{name}_rank{rank}.npz'), stage_ms=st, stages=np.array(STAGES), pass_ms=pass_ms,
                            pass_start=np.array(starts), t_end=ends, nvml=smp.result['samples'], viol_ns=np.array(smp.result['viol_ns']),
                            stage_mhz=mhz)
        sel = pass_ms[1:] if len(pass_ms) > 2 else pass_ms
        busy = smp.result['samples']; busy = busy[(busy[:, 0] >= starts[0]) & (busy[:, 0] <= ends)]
        mine = {'rank': rank, 'pass_ms_med': float(np.median(sel)),
                'stage_ms': {s: float(np.median((st[1:] if len(st) > 2 else st)[:, :, i].sum(1))) for i, s in enumerate(STAGES)},
                'viol_ms': (smp.result['viol_ns'][1] - smp.result['viol_ns'][0]) / 1e6,
                'power_w_med': float(np.median(busy[:, 2]) / 1e3) if len(busy) else None,
                'energy_j': float((busy[-1, 4] - busy[0, 4]) / 1e3) if len(busy) > 1 else None,
                'mhz': {s: float(np.nanmedian(mhz[:, :, i])) for i, s in enumerate(STAGES)} if use_probe else None}
        allm = [None] * N
        dist.all_gather_object(allm, mine)
        if rank == 0:
            row = {'run': name, 'mode': a.mode, 'moe': a.moe, 'regime': regime, 'data': d, 'rep': rep, 'passes': len(pass_ms),
                   'tokens_per_rank': T, 'layers': a.layers, 'probe': use_probe, 'ranks': allm}
            summ.write(json.dumps(row) + '\n'); summ.flush()
            s0 = allm[0]['stage_ms']
            log(f'{ci + 1}/{len(configs)} {name}: passes {len(pass_ms)} pass ms max {max(m["pass_ms_med"] for m in allm):.1f} '
                f'[{min(m["pass_ms_med"] for m in allm):.1f}] stages r0 {{{", ".join(f"{k}: {v:.0f}" for k, v in s0.items())}}} '
                f'viol ms {[round(m["viol_ms"]) for m in allm]}')
    for d in (datas if a.profile_runs else []):
        from torch.profiler import profile, ProfilerActivity
        torch.cuda.synchronize(); dist.barrier(); time.sleep(a.rest_s)
        t_end = time.time() + 6.0
        while True:
            ev = [[torch.cuda.Event(enable_timing=True) for _ in range(NE)] for _ in range(NI)]
            run_pass(d, ev, 0)
            stop = torch.tensor([1 if time.time() >= t_end else 0], device='cuda'); dist.all_reduce(stop)
            if stop.item():
                break
        ev = [[torch.cuda.Event(enable_timing=True) for _ in range(NE)] for _ in range(NI)]
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            run_pass(d, ev, 0)
            torch.cuda.synchronize()
        wall = ev[0][0].elapsed_time(ev[-1][NE - 1])
        iv = sorted((e.time_range.start, e.time_range.end) for e in prof.events()
                    if e.device_type.name == 'CUDA' and e.time_range.end > e.time_range.start)
        busy, cs_, ce_ = 0.0, None, None
        for st_, en_ in iv:
            if cs_ is None or st_ > ce_:
                if cs_ is not None:
                    busy += ce_ - cs_
                cs_, ce_ = st_, en_
            else:
                ce_ = max(ce_, en_)
        if cs_ is not None:
            busy += ce_ - cs_
        span = (iv[-1][1] - iv[0][0]) / 1e3 if iv else 0
        res = {'rank': rank, 'data': d, 'wall_ms': wall, 'gpu_busy_ms': busy / 1e3, 'kernel_span_ms': span, 'n_kernels': len(iv)}
        allr = [None] * N
        dist.all_gather_object(allr, res)
        if rank == 0:
            with open(os.path.join(a.out, 'profile.jsonl'), 'a') as f:
                for r_ in allr:
                    f.write(json.dumps(r_) + '\n')
            log(f'profile {d}: wall {wall:.0f} ms, GPU busy {[round(r_["gpu_busy_ms"]) for r_ in allr]} ms, kernels {len(iv)}')
    V.MoE.destroy_buffers()
    dist.barrier(); dist.destroy_process_group()


if __name__ == '__main__':
    main()
