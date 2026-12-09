"""D1: per path, does the flip-k cost follow a DBI wire count, min(k, 9-k), or the bit count k?
python -I toggle/d1_analyze.py <data dir> <fig dir>
For each path (read, pf, readl2, smem, dsmem, h2d, p2pr) and power column (GPU side = board - HBM rail, HBM rail; for p2pr
also the peer board), fit  fk_k - ck_k = a + b k + c min(k, 9-k)  over k = 1..8 and compare with a straight line in k.
Also: zero / r50 / r50i / bf16n / bf16i (r50i, bf16i: free software inversion, the upper bound of a software DBI code)."""
import sys, os, csv, glob
from collections import defaultdict
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

D, O = sys.argv[1], sys.argv[2]; os.makedirs(O, exist_ok=True)
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
PATHS = ['read', 'pf', 'readl2', 'dsmem', 'smem', 'p2pr', 'h2d']
LAB = {'read': 'HBM -> SM (read)', 'pf': 'HBM -> L2 only (prefetch)', 'readl2': 'L2 -> SM (no HBM)',
       'dsmem': 'SM -> SM (DSMEM)', 'smem': 'SM-local shared mem', 'p2pr': 'NVLink read (GPU 0 side)', 'h2d': 'PCIe host -> GPU'}
R = {}
for op in PATHS:
    f = os.path.join(D, f'{op}.csv')
    if not os.path.exists(f): continue
    d = defaultdict(list)
    for r in csv.DictReader(open(f)):
        # NVML glitches: board > 1100 W (impossible under the cap), or energy-counter power far from the mean of the 10 ms
        # samples in the same window (seen with a stalled sampler, n << 290). At the cap the two differ by up to ~30 W normally.
        if r['op'] == 'idle': continue
        dd = abs(float(r['board_w']) - float(r['pg_w']))
        if float(r['board_w']) > 1100 or dd > 60 or (dd > 25 and int(r['n']) < 230):
            print(f'dropped glitch row: {op} pass {r["pass"]} {r["pat"]} board {r["board_w"]} sampled {r["pg_w"]} n {r["n"]}'); continue
        d[r['pat']].append(r)
    if d: R[op] = d
def m(op, p, c):
    v = R[op].get(p); return float(np.mean([float(x[c]) for x in v])) if v else float('nan')
def gpu(op, p): return m(op, p, 'board_w') - m(op, p, 'pm_w')
k = np.arange(1, 9); dbi = np.minimum(k, 9 - k)

print('| path | GB/s (r50) | board W zero / r50 | power | per bit k (W) | per DBI wire flip (W) | rmse | rmse, line in k | verdict |')
print('|---|---|---|---|---|---|---|---|---|')
curves = {}
for op in PATHS:
    if op not in R: continue
    cols = [('GPU side', lambda p: gpu(op, p)), ('HBM rail', lambda p: m(op, p, 'pm_w'))]
    if op == 'p2pr': cols.append(('peer board', lambda p: m(op, p, 'peer_w')))
    for cname, fn in cols:
        y = np.array([fn(f'fk{i}') - fn(f'ck{i}') for i in k])
        if np.isnan(y).any(): continue
        A = np.c_[np.ones(8), k, dbi]; c, *_ = np.linalg.lstsq(A, y, rcond=None)
        A1 = np.c_[np.ones(8), k]; c1, *_ = np.linalg.lstsq(A1, y, rcond=None)
        r3, r1 = np.sqrt(np.mean((A @ c - y) ** 2)), np.sqrt(np.mean((A1 @ c1 - y) ** 2))
        span = y.max() - y.min()
        verdict = ('flat' if span < 8 else 'DBI-like' if (c[2] > 2 * abs(c[1]) and r1 > 2 * r3) else 'linear in k')
        curves[(op, cname)] = (y, A @ c)
        print(f'| {op} | {m(op,"r50","gbps"):.0f} | {m(op,"zero","board_w"):.0f} / {m(op,"r50","board_w"):.0f} | {cname} | '
              f'{c[1]:+.1f} | {c[2]:+.1f} | {r3:.1f} | {r1:.1f} | {verdict} (range {span:.0f} W) |')

print('\n| path | pattern | tog32 | GB/s | board W | GPU side W | HBM rail W | SM MHz | reasons |')
print('|---|---|---|---|---|---|---|---|---|')
for op in PATHS:
    if op not in R: continue
    for p in ('zero', 'r50', 'r50i', 'bf16n', 'bf16i', 'alt32'):
        if p not in R[op]: continue
        rs = sorted({x['reasons'] for x in R[op][p]})
        print(f'| {op} | {p} | {m(op,p,"tog_lag32"):.3f} | {m(op,p,"gbps"):.0f} | {m(op,p,"board_w"):.1f} | {gpu(op,p):.1f} | '
              f'{m(op,p,"pm_w"):.1f} | {m(op,p,"sm_mhz"):.0f} | {",".join(rs)} |')
print('\nfree software inversion, saving vs the uncoded data (board W; share of the data cost over zero):')
for op in PATHS:
    if op not in R: continue
    for a, b in (('r50', 'r50i'), ('bf16n', 'bf16i')):
        if a in R[op] and b in R[op]:
            s = m(op, a, 'board_w') - m(op, b, 'board_w'); dc = m(op, a, 'board_w') - m(op, 'zero', 'board_w')
            print(f'  {op:7s} {a:6s}: {s:+6.1f} W board, {m(op,a,"pm_w")-m(op,b,"pm_w"):+5.1f} W HBM rail, '
                  f'{100*s/dc if dc > 5 else float("nan"):5.1f} % of ({a} - zero = {dc:.0f} W); '
                  f'SM {m(op,a,"sm_mhz"):.0f} -> {m(op,b,"sm_mhz"):.0f} MHz; GB/s {m(op,a,"gbps"):.0f} -> {m(op,b,"gbps"):.0f}')

ops = [op for op in PATHS if op in R]
fig, ax = plt.subplots(1, len(ops), figsize=(2.6 * len(ops), 2.9), sharey=False)
ax = np.atleast_1d(ax)
for a, op in zip(ax, ops):
    for cname, col in (('GPU side', '#0072B2'), ('HBM rail', '#D55E00'), ('peer board', '#009E73')):
        if (op, cname) in curves:
            y, fit = curves[(op, cname)]
            a.plot(k, y, 'o', ms=3.5, color=col, label=cname); a.plot(k, fit, '-', lw=1, color=col, alpha=0.6)
    a.set_title(LAB[op], fontsize=8.5); a.set_xticks([1, 4, 8]); a.axvline(4.5, color='0.85', ls=':', lw=1)
    a.set_xlabel('bits flipped per byte (k)')
ax[0].set_ylabel('flipping minus constant (W)'); ax[0].legend(frameon=False, fontsize=7)
fig.suptitle('Where is the DBI-like cost? A peak at k = 4 means the path codes bytes like DBI', fontsize=9.5)
fig.tight_layout(); fig.savefig(os.path.join(O, 'd1_paths.png'), dpi=160); plt.close(fig)
print('\nfigure', os.path.join(O, 'd1_paths.png'))
