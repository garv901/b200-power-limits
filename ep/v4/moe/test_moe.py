"""Check and time the V4-Pro MoE paths on one layer with real weights.
  python test_moe.py --ckpt DIR --layer 30 --ep 4 --paths G1,M,G2 --tokens 16384 [--tp-test]
EP paths run on --ep ranks (mp.spawn). --tp-test (1 GPU): TPF path for rank 0 of TP8, checked against the reference.
Prints: correctness vs fp32 reference (first 64 tokens of every rank), ms per layer for real / urand / zero (2 s loop),
and whether the replayed routing was used (per-expert counts hash equal across modes).
"""
import argparse, hashlib, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import torch.distributed as dist
import v4moe as V


def calc_diff(x, y):
    x, y = x.double(), y.double()
    d = (x * x + y * y).sum()
    return float(1 - 2 * (x * y).sum() / d) if d > 0 else 0.0


def timeit(fn, secs=2.0):
    for _ in range(2):
        fn()
    torch.cuda.synchronize(); dist.barrier() if dist.is_initialized() else None
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    n, t_end = 0, time.time() + secs
    e0.record()
    while True:
        fn(); n += 1
        torch.cuda.synchronize()
        stop = torch.tensor([time.time() >= t_end], device='cuda', dtype=torch.int)
        if dist.is_initialized():
            dist.all_reduce(stop)
        if stop.item():
            break
    e1.record(); torch.cuda.synchronize()
    return e0.elapsed_time(e1) / n


def run(local_rank, a):
    torch.cuda.set_device(local_rank)
    N = a.ep
    dist.init_process_group('nccl', init_method=f'tcp://127.0.0.1:{a.port}', rank=local_rank, world_size=N,
                            device_id=torch.device('cuda', local_rank))
    rank, g = dist.get_rank(), dist.group.WORLD
    log = (lambda *s: print(*s, flush=True)) if rank == 0 else (lambda *s: None)
    ck = V.Ckpt(a.ckpt)
    L, T = a.layer, a.tokens
    El = V.E // N
    rb = V.load_routed(ck, L, rank * El, (rank + 1) * El)
    sw = V.load_shared(ck, L)
    gate = V.load_gate(ck, L)
    gen = torch.Generator(device='cuda'); gen.manual_seed(7 + rank)
    x_real = (torch.randn(T, V.H, device='cuda', generator=gen) * a.rms).to(torch.bfloat16)
    tok = torch.randint(0, 129280, (T,), device='cuda', generator=gen)
    r = V.Router(gate, L)
    r(x_real, tok, None, None)
    ids = r.last_live_ids
    sc = torch.nn.functional.softplus(torch.nn.functional.linear(x_real.float(), gate['w'].float())).sqrt()
    w = sc.gather(1, ids); w = (w / w.sum(-1, keepdim=True) * V.ROUTE_SCALE).float()
    log(f'layer {L} ep{N} tokens/rank {T} experts/rank {El}')
    for path in a.paths.split(','):
        res = {}
        for data in ('real', 'urand', 'zero'):
            m = V.MoE(path, L, V.variant(rb, data), V.variant(sw, data), gate, g, rank, N, T)
            x = torch.zeros_like(x_real) if data == 'zero' else x_real
            if data == 'real':
                y = m.forward(x, tok, ids, w)
                R = min(64, T)
                # reference: gather the first R tokens of all ranks, every rank computes its experts' share, all-reduce
                xs = [torch.empty(R, V.H, dtype=x.dtype, device='cuda') for _ in range(N)]; dist.all_gather(xs, x[:R].contiguous())
                ii = [torch.empty(R, V.K, dtype=ids.dtype, device='cuda') for _ in range(N)]; dist.all_gather(ii, ids[:R].contiguous())
                ww = [torch.empty(R, V.K, dtype=torch.float32, device='cuda') for _ in range(N)]; dist.all_gather(ww, w[:R].contiguous())
                Y = V.reference(torch.cat(xs), torch.cat(ii), torch.cat(ww), rb, None, rank * El, El)
                dist.all_reduce(Y)
                Y = Y[rank * R:(rank + 1) * R] + V.reference(x[:R], ids[:R], w[:R], rb, sw, -1, 0)
                d = calc_diff(y[:R].float(), Y)
                fin = bool(torch.isfinite(y).all())
                dd = torch.tensor([d], device='cuda'); dist.all_reduce(dd, op=dist.ReduceOp.MAX)
                log(f'{path}: diff vs fp32 reference {dd.item():.2e} finite {fin}')
            ms = timeit(lambda: m.forward(x, tok, ids, w), a.secs)
            msm = torch.tensor([ms], device='cuda'); dist.all_reduce(msm, op=dist.ReduceOp.MAX)
            h = hashlib.md5(torch.bincount(m.router.last_live_ids.flatten(), minlength=V.E).cpu().numpy().tobytes()).hexdigest()[:8]
            res[data] = msm.item()
            log(f'{path} {data}: {msm.item():.2f} ms/layer; live-router counts hash {h} (replayed ids used regardless)')
            del m; torch.cuda.empty_cache()
        log(f'{path}: urand/zero {res["urand"] / res["zero"]:.3f} real/zero {res["real"] / res["zero"]:.3f}')
        V.MoE.destroy_buffers()
    # what live routing does on zero input (the reason for replay)
    r(torch.zeros_like(x_real), tok, None, None)
    zc = torch.bincount(r.last_live_ids.flatten(), minlength=V.E)
    rc = torch.bincount(ids.flatten(), minlength=V.E)
    per_rank = lambda c: [int(c[i * El:(i + 1) * El].sum()) for i in range(N)]
    log(f'live routing, real-like input: experts used {int((rc > 0).sum())}, tokens per rank {per_rank(rc)}')
    log(f'live routing, zero input:      experts used {int((zc > 0).sum())}, tokens per rank {per_rank(zc)}, top experts {zc.topk(6).indices.tolist()}')
    dist.barrier(); dist.destroy_process_group()


def tp_test(a):
    """1 GPU: TP8 rank 0 slice (all experts, columns 0..I/8) with the TPF path, vs reference of the same slice."""
    torch.cuda.set_device(0)
    dist.init_process_group('nccl', init_method=f'tcp://127.0.0.1:{a.port}', rank=0, world_size=1)
    ck = V.Ckpt(a.ckpt); L, T, tp = a.layer, a.tokens, 8
    Ii = V.I // tp
    rb = V.load_routed(ck, L, 0, V.E, 0, Ii)
    sw = V.load_shared(ck, L, 0, Ii)
    gate = V.load_gate(ck, L)
    gen = torch.Generator(device='cuda'); gen.manual_seed(7)
    x = (torch.randn(T, V.H, device='cuda', generator=gen) * a.rms).to(torch.bfloat16)
    tok = torch.randint(0, 129280, (T,), device='cuda', generator=gen)
    r = V.Router(gate, L); r(x, tok, None, None); ids = r.last_live_ids
    sc = torch.nn.functional.softplus(torch.nn.functional.linear(x.float(), gate['w'].float())).sqrt()
    w = sc.gather(1, ids); w = (w / w.sum(-1, keepdim=True) * V.ROUTE_SCALE).float()
    res = {}
    for data in ('real', 'urand', 'zero'):
        m = V.MoE('TPF', L, V.variant(rb, data), V.variant(sw, data), gate, dist.group.WORLD, 0, 1, T, tp=tp)
        xx = torch.zeros_like(x) if data == 'zero' else x
        if data == 'real':
            y = m.forward(xx, tok, ids, w)
            Y = V.reference(x[:64], ids[:64], w[:64], rb, sw, 0, V.E)
            print(f'TPF tp8 slice: diff vs fp32 reference {calc_diff(y[:64].float(), Y):.2e} finite {bool(torch.isfinite(y).all())}', flush=True)
        res[data] = timeit(lambda: m.forward(xx, tok, ids, w), a.secs)
        print(f'TPF {data}: {res[data]:.2f} ms/layer (one rank of TP8, {T} tokens)', flush=True)
    print(f'TPF: urand/zero {res["urand"] / res["zero"]:.3f} real/zero {res["real"] / res["zero"]:.3f}', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', required=True)
    p.add_argument('--layer', type=int, default=30)
    p.add_argument('--ep', type=int, default=4)
    p.add_argument('--paths', default='G1,M,G2')
    p.add_argument('--tokens', type=int, default=16384)
    p.add_argument('--rms', type=float, default=1.0)
    p.add_argument('--secs', type=float, default=2.0)
    p.add_argument('--port', type=int, default=29611)
    p.add_argument('--tp-test', action='store_true')
    a = p.parse_args()
    if a.tp_test:
        tp_test(a)
    else:
        torch.multiprocessing.spawn(run, args=(a,), nprocs=a.ep)
