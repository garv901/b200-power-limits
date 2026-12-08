"""Bit-pattern power study: summary tables and fits.
python -I toggle/analyze.py <data dir> [kind ...]   (kinds = csv prefixes; default hbm l2 pcie comp plain)

Per (kind, op, pattern): mean over passes and boards of board power (NVML energy counter), memory-rail power
(POWER_AVERAGE scope MEMORY), bandwidth and temperatures; deltas vs the zero pattern of the same op.
Fit on the random family (zero, r06..r94, ones): P(p) = a + b*p + c*2p(1-p), where p = fraction of 1 bits.
In this family p and 1-p have the same toggle rate 2p(1-p), so b is the cost of 1s and c the cost of toggles."""
import sys, glob, os, csv
from collections import defaultdict
import numpy as np

D = sys.argv[1]; kinds = sys.argv[2:] or ['hbm', 'l2', 'pcie', 'comp', 'plain']
rows = []
for k in kinds:
    for f in sorted(glob.glob(os.path.join(D, f'{k}_g*.csv'))):
        for r in csv.DictReader(open(f)):
            r['kind'] = k; rows.append(r)
if not rows: sys.exit('no csv')
num = ('ones_frac', 'tog_lag4', 'tog_lag32', 'tog_lag64', 'gbps', 'board_w', 'pm_w', 'tg', 'tm', 'sm_mhz', 'mem_mhz')
for r in rows:
    for c in num: r[c] = float(r[c])
idle = [r for r in rows if r['op'] == 'idle']
idw = np.mean([r['board_w'] for r in idle]); idm = np.mean([r['pm_w'] for r in idle])
print(f'idle: board {idw:.1f} W, memory rail {idm:.1f} W ({len(idle)} windows; boards {sorted({r["bus"] for r in idle})})')
G = defaultdict(list)
for r in rows:
    if r['op'] != 'idle': G[(r['kind'], r['op'], r['pat'])].append(r)
FAM = ['zero', 'r06', 'r12', 'r25', 'r50', 'r75', 'r88', 'r94', 'ones']
def m(lst, c): return float(np.mean([x[c] for x in lst]))
def sd(lst, c): return float(np.std([x[c] for x in lst], ddof=1)) if len(lst) > 1 else float('nan')
for k, op in sorted({(a, b) for a, b, _ in G}):
    pats = {p: v for (a, b, p), v in G.items() if a == k and b == op}
    z = pats.get('zero')
    print(f'\n## {k} / {op}\n')
    print('| pattern | 1s | toggles 4B | toggles 32B | GB/s | board W | sd | vs zero | HBM rail W | vs zero | GPU C | HBM C | SM MHz | board-idle pJ/bit | n |')
    print('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
    for p, v in sorted(pats.items(), key=lambda kv: m(kv[1], 'board_w')):
        b, mm, g = m(v, 'board_w'), m(v, 'pm_w'), m(v, 'gbps')
        db = b - m(z, 'board_w') if z else float('nan'); dm = mm - m(z, 'pm_w') if z else float('nan')
        pj = (b - idw) / (g * 8e9) * 1e12 if g > 0 else float('nan')
        print(f'| {p} | {m(v,"ones_frac"):.3f} | {m(v,"tog_lag4"):.3f} | {m(v,"tog_lag32"):.3f} | {g:.0f} | {b:.1f} | {sd(v,"board_w"):.1f} | {db:+.1f} | '
              f'{mm:.1f} | {dm:+.1f} | {m(v,"tg"):.1f} | {m(v,"tm"):.1f} | {m(v,"sm_mhz"):.0f} | {pj:.2f} | {len(v)} |')
    fam = [p for p in FAM if p in pats]
    if len(fam) >= 5:
        pp = np.array([m(pats[p], 'ones_frac') for p in fam]); X = np.c_[np.ones_like(pp), pp, 2 * pp * (1 - pp)]
        for c, lab in (('board_w', 'board'), ('pm_w', 'HBM rail')):
            y = np.array([m(pats[p], c) for p in fam]); cf, *_ = np.linalg.lstsq(X, y, rcond=None); yh = X @ cf
            r2 = 1 - ((y - yh) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-9)
            print(f'\nfit {lab}: P = {cf[0]:.1f} {cf[1]:+.1f}*p {cf[2]:+.1f}*2p(1-p)  R2 {r2:.3f}  -> all-1s minus all-0s {cf[1]:+.1f} W; '
                  f'random(p=.5) minus zero {0.5*cf[1]+0.5*cf[2]:+.1f} W')
