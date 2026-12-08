"""E1: per-board comparison of the base-study cells.
python -I toggle/e1_boards.py <dir> [<dir> ...]   (E1 data dirs plus the base-study dirs, e.g. toggle_28411)

Prints per board: board power and HBM-rail power for key (kind, op, pattern) cells, the random-minus-zero deltas,
SM clock under random data, and the copy-op fit P = a + b*p + c*2p(1-p) (b: cost of 1s, c: cost of toggles)."""
import sys, glob, os, csv
from collections import defaultdict
import numpy as np

R = defaultdict(list)
for D in sys.argv[1:]:
    for f in glob.glob(os.path.join(D, '*_g*.csv')):
        kind = os.path.basename(f).split('_g')[0]
        if kind not in ('hbm', 'plain', 'l2', 'pcie', 'comp'): continue
        if kind == 'plain': kind = 'hbm'
        for r in csv.DictReader(open(f)):
            if r['op'] != 'idle': R[(r['bus'], kind, r['op'], r['pat'])].append(r)
def m(k, c): v = R.get(k); return float(np.mean([float(x[c]) for x in v])) if v else float('nan')
boards = sorted({k[0] for k in R})
cells = [('hbm', 'read', 'zero'), ('hbm', 'read', 'r50'), ('hbm', 'read', 'bf16n'), ('hbm', 'read', 'alt32'),
         ('hbm', 'write', 'zero'), ('hbm', 'write', 'r50'), ('hbm', 'copy', 'zero'), ('hbm', 'copy', 'r50'),
         ('l2', 'readl2', 'zero'), ('l2', 'readl2', 'r50'), ('pcie', 'h2d', 'zero'), ('pcie', 'h2d', 'r50'),
         ('comp', 'read', 'zero'), ('comp', 'read', 'alt32'), ('comp', 'write', 'r50')]
print('| cell | ' + ' | '.join(b[-7:-5] for b in boards) + ' | spread |')
print('|---' * (len(boards) + 2) + '|')
for c in cells:
    for col, lab in (('board_w', 'board W'), ('pm_w', 'HBM W')):
        v = [m((b,) + c, col) for b in boards]
        if all(np.isnan(v)): continue
        vv = [x for x in v if not np.isnan(x)]
        print(f'| {"/".join(c)} {lab} | ' + ' | '.join('' if np.isnan(x) else f'{x:.0f}' for x in v) + f' | {max(vv) - min(vv):.0f} |')
for op in ('read', 'write', 'copy'):
    for col, lab in (('board_w', 'board'), ('pm_w', 'HBM')):
        d = [m((b, 'hbm', op, 'r50'), col) - m((b, 'hbm', op, 'zero'), col) for b in boards]
        print(f'| {op} random-zero {lab} W | ' + ' | '.join(f'{x:+.0f}' for x in d) + f' | {np.nanmax(d) - np.nanmin(d):.0f} |')
    s = [m((b, 'hbm', op, 'r50'), 'sm_mhz') for b in boards]
    g = [m((b, 'hbm', op, 'r50'), 'gbps') / m((b, 'hbm', op, 'zero'), 'gbps') - 1 for b in boards]
    print(f'| {op} r50 SM MHz | ' + ' | '.join(f'{x:.0f}' for x in s) + ' | |')
    print(f'| {op} r50 vs zero bandwidth | ' + ' | '.join(f'{100*x:+.1f}%' for x in g) + ' | |')
FAM = ['zero', 'r06', 'r12', 'r25', 'r50', 'r75', 'r88', 'r94', 'ones']
print('\ncopy fit per board (board W; HBM W):')
for b in boards:
    out = []
    for col in ('board_w', 'pm_w'):
        ps = [p for p in FAM if (b, 'hbm', 'copy', p) in R]
        if len(ps) < 5: continue
        p = np.array([m((b, 'hbm', 'copy', q), 'ones_frac') for q in ps]); y = np.array([m((b, 'hbm', 'copy', q), col) for q in ps])
        cf, *_ = np.linalg.lstsq(np.c_[np.ones_like(p), p, 2 * p * (1 - p)], y, rcond=None)
        out.append(f'{col}: a {cf[0]:.0f}  1s {cf[1]:+.1f}  toggles {cf[2]:+.0f}')
    print(b, ' | '.join(out))
