"""1 GPU: FP8 x FP4 expert GEMM (DeepGEMM recipe_b=(1, 32)) against a BF16 reference; real V4-Pro FP4 weights load and
dequantise to sane values; FP4 vs FP8 GEMM speed, urand vs zero, on the v4pro EP4 shape.
    python ep/smoke/smoke_fp4.py [--shard PATH --layer N]
"""
import argparse, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'harness'))
import torch
import deep_gemm
from deep_gemm.utils.math import cast_back_from_fp4
from shapes import SHAPES
from experts import ExpertBank, mk_alignment, contiguous_layout, gate_up, calc_diff, cast_act, expert_layer

p = argparse.ArgumentParser()
p.add_argument('--shard', default='')
p.add_argument('--layer', type=int, default=30)
a = p.parse_args()
torch.manual_seed(0)
sh = SHAPES['v4pro']
align = mk_alignment()
nl, tpe = 8, 1024
x = torch.randn(nl * tpe, sh.hidden, dtype=torch.bfloat16, device='cuda')
lay, m = contiguous_layout([tpe] * nl, align)
xp = torch.zeros(m, sh.hidden, dtype=torch.bfloat16, device='cuda')
rows = (lay >= 0).nonzero().squeeze(1)
xp[rows] = x
xq = cast_act(xp)
xdq = (xq[0].float().view(m, -1, 128) * xq[1].float().view(m, -1, 1)).view(m, -1)

for wfmt in ('fp8', 'fp4'):
    b = ExpertBank(sh, nl, data='urand', seed=1, keep_bf16_expert0=True, wfmt=wfmt)
    h = gate_up(xq, b, lay)
    if wfmt == 'fp4':
        wd = cast_back_from_fp4(b.w13[0][0], b.w13[1][0], gran_k=32).float()
    else:
        w = b.w13
        wd = (w[0][0].float().view(w[0].shape[1] // 128, 128, -1, 128) * w[1][0].view(w[0].shape[1] // 128, 1, -1, 1)).view(w[0].shape[1], -1)
    ref = xdq[:tpe] @ wd.t()
    print(f'{wfmt}: gate_up expert0 diff vs dequantised ref {calc_diff(h[:tpe], ref):.2e}; vs bf16 weights {calc_diff(h[:tpe], xdq[:tpe] @ b.ref[0].float().t()):.2e}', flush=True)

if a.shard:
    from real_weights import loader
    for wfmt in ('fp4', 'fp8'):
        t0 = time.time()
        rb = ExpertBank(sh, nl, data='real', wfmt=wfmt, real=loader(a.shard, a.layer, sh, 0, nl, wfmt))
        if wfmt == 'fp4':
            wd = cast_back_from_fp4(rb.w13[0][0], rb.w13[1][0], gran_k=32).float()
            print(f'real fp4 layer {a.layer}: load {time.time() - t0:.1f} s; expert0 w13 std {wd.std():.3e} absmax {wd.abs().max():.3e} '
                  f'zero frac {(wd == 0).float().mean():.3f}; row std min/max {wd.std(1).min():.2e}/{wd.std(1).max():.2e}', flush=True)
        h = gate_up(xq, rb, lay)
        print(f'real {wfmt}: gate_up out std {h[:tpe].float().std():.3e} finite {torch.isfinite(h).all().item()}', flush=True)

# speed: full expert layer (gate_up, swiglu+quant, down), 8 experts x 1024 rows repeated for 2 s
big_nl, big_tpe = 96, 1024
lay, m = contiguous_layout([big_tpe] * big_nl, align)
for wfmt in ('fp8', 'fp4'):
    for data in ('urand', 'zero'):
        b = ExpertBank(sh, big_nl, data=data, seed=2, wfmt=wfmt)
        xin = torch.randn(m, sh.hidden, dtype=torch.bfloat16, device='cuda') if data == 'urand' else torch.zeros(m, sh.hidden, dtype=torch.bfloat16, device='cuda')
        xq = cast_act(xin)
        for _ in range(3):
            expert_layer(xq, b, lay)
        torch.cuda.synchronize(); time.sleep(2)
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        n = 0; t_end = time.time() + 2.0
        e0.record()
        while time.time() < t_end:
            for _ in range(10):
                expert_layer(xq, b, lay)
            n += 10
            torch.cuda.synchronize()
        e1.record(); torch.cuda.synchronize()
        ms = e0.elapsed_time(e1) / n
        fl = 2 * m * sh.hidden * 3 * sh.inter
        print(f'speed {wfmt} {data}: {ms:.2f} ms/layer, {fl / ms / 1e9:.0f} TFLOP/s ({n} layers)', flush=True)
        del b
print('ok')
