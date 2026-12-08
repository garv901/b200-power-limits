"""Figures for the bit-pattern power study.
python -I toggle/figs.py <job 1 data dir> <out dir>
fig A: board and HBM-rail power vs fraction of 1 bits for random data (read, write, copy, L2 read); the curve is a parabola
       (toggles) with a small tilt (1s). fig B: HBM-rail and board power for "flip every k bytes" patterns vs k.
fig C: PCIe h2d/d2h board power per pattern."""
import sys, glob, os, csv
from collections import defaultdict
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

D, O = sys.argv[1], sys.argv[2]; os.makedirs(O, exist_ok=True)
R = defaultdict(list)
for f in glob.glob(os.path.join(D, '*_g*.csv')):
    for r in csv.DictReader(open(f)):
        if r['op'] != 'idle': R[(r['op'], r['pat'])].append(r)
def m(op, p, c): v = R.get((op, p)); return float(np.mean([float(x[c]) for x in v])) if v else np.nan
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
C = {'read': '#0072B2', 'write': '#D55E00', 'copy': '#009E73', 'readl2': '#CC79A7'}
L = {'read': 'HBM read', 'write': 'HBM write', 'copy': 'HBM copy', 'readl2': 'L2 read (no HBM)'}

FAM = ['zero', 'r06', 'r12', 'r25', 'r50', 'r75', 'r88', 'r94', 'ones']
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
for op in ('read', 'write', 'copy', 'readl2'):
    pats = [p for p in FAM if (op, p) in R]
    p = np.array([m(op, q, 'ones_frac') for q in pats])
    for a, col in zip(ax, ('board_w', 'pm_w')):
        y = np.array([m(op, q, col) for q in pats])
        a.plot(p, y, 'o-', color=C[op], label=L[op], ms=4)
        if op == 'read' and col == 'board_w':
            a.plot(p[p == 0.5], y[p == 0.5], 'o', mfc='none', mec='k', ms=10)
for a, t in zip(ax, ('Board power (W)', 'HBM rail power (W)')):
    a.set_xlabel('fraction of 1 bits in random data (p)'); a.set_ylabel(t); a.set_xticks([0, .25, .5, .75, 1])
ax[0].axhline(1000, color='0.5', ls='--', lw=1); ax[0].text(0.02, 1003, '1000 W cap', color='0.4', fontsize=8, va='bottom')
ax[0].legend(frameon=False, fontsize=8, loc='lower center')
ax[0].set_title('Toggles cost power, 1s barely do\n(p and 1-p have the same toggle rate 2p(1-p))', fontsize=10)
ax[1].set_title('HBM rail: symmetric in p, so no cost for 1s', fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(O, 'toggle_vs_ones.png'), dpi=160); plt.close(fig)

KS = [('zero', None), ('alt4', 4), ('alt16', 16), ('alt32', 32), ('alt64', 64), ('alt128', 128), ('alt256', 256), ('alt4k', 4096)]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
for op in ('read', 'write', 'copy'):
    ks = [k for _, k in KS[1:]]
    for a, col in zip(ax, ('pm_w', 'board_w')):
        z = m(op, 'zero', col); y = [m(op, n, col) - z for n, k in KS[1:]]
        a.plot(ks, y, 'o-', color=C[op], label=L[op], ms=4)
        a.axhline(m(op, 'r50', col) - z, color=C[op], ls=':', lw=1)
for a, t in zip(ax, ('HBM rail power vs zero data (W)', 'Board power vs zero data (W)')):
    a.set_xscale('log', base=2); a.set_xticks([4, 16, 32, 64, 128, 256, 4096]); a.set_xticklabels(['4', '16', '32', '64', '128', '256', '4K'])
    a.set_xlabel('pattern: all bits flip every k bytes (k)'); a.set_ylabel(t)
ax[0].set_title('Flipping every 32 B costs the most on the HBM rail\n(dotted: random data)', fontsize=10)
ax[1].legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(O, 'flip_period.png'), dpi=160); plt.close(fig)

PP = ['zero', 'ones', 'c55', 'alt32', 'r12', 'r88', 'bf16n', 'r50']
fig, ax = plt.subplots(figsize=(6.5, 3.4)); x = np.arange(len(PP)); w = 0.2
for i, op in enumerate(('h2d', 'd2h', 'read')):
    y = [m(op, p, 'board_w') - m(op, 'zero', 'board_w') for p in PP]
    ax.bar(x + (i - 1) * w, y, w, color={'h2d': '#56B4E9', 'd2h': '#E69F00', 'read': '#0072B2'}[op],
           label={'h2d': 'PCIe host→GPU (56 GB/s)', 'd2h': 'PCIe GPU→host (56 GB/s)', 'read': 'HBM read (6.9 TB/s)'}[op])
ax.set_xticks(x); ax.set_xticklabels(PP, fontsize=8); ax.set_ylabel('board power vs zero data (W)')
ax.set_title('PCIe copies: no data dependence (within ±4 W)', fontsize=10); ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(O, 'pcie_vs_hbm.png'), dpi=160); plt.close(fig)
print('wrote', O)
