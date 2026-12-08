"""E5 analysis: per path, power with each pattern and the data cost (pattern minus zero), board and HBM rail.
python -I toggle/e5/analyze.py <data dir> [fig dir]"""
import sys, glob, os, csv
from collections import defaultdict
import numpy as np

D = sys.argv[1]; F = sys.argv[2] if len(sys.argv) > 2 else None
R = defaultdict(list)
for f in sorted(glob.glob(os.path.join(D, 'e5_g*.csv'))):
    for r in csv.DictReader(open(f)): R[(r['path'], r['pat'])].append(r)
def m(k, c): v = R.get(k); return float(np.mean([float(x[c]) for x in v])) if v else float('nan')
def sd(k, c): v = R.get(k); return float(np.std([float(x[c]) for x in v], ddof=1)) if v and len(v) > 1 else float('nan')
PATHS = [p for p in ['pf', 'tma', 'ldg', 'ldg148', 'ldg74', 'ldg37', 'l2'] if (p, 'zero') in R]
PATS = ['zero', 'alt32', 'bf16n', 'r50']
print('boards:', sorted({x['bus'] for v in R.values() for x in v}), ' windows per cell:', {k: len(v) for k, v in list(R.items())[:1]})
print('\n| path | GB/s zero | GB/s r50 | board W zero | alt32 | bf16n | r50 | r50-zero board | sd | HBM rail zero | r50-zero rail | SM MHz zero / r50 | reasons r50 |')
print('|---|---|---|---|---|---|---|---|---|---|---|---|---|')
out = {}
for p in PATHS:
    z, r = (p, 'zero'), (p, 'r50')
    db = m(r, 'board_w') - m(z, 'board_w'); dm = m(r, 'pm_w') - m(z, 'pm_w')
    out[p] = (db, dm, m(z, 'gbps'), m(r, 'gbps'))
    print(f'| {p} | {m(z,"gbps"):.0f} | {m(r,"gbps"):.0f} | {m(z,"board_w"):.1f} | {m((p,"alt32"),"board_w"):.1f} | {m((p,"bf16n"),"board_w"):.1f} | '
          f'{m(r,"board_w"):.1f} | {db:+.1f} | {np.hypot(sd(r,"board_w"), sd(z,"board_w")):.1f} | {m(z,"pm_w"):.1f} | {dm:+.1f} | '
          f'{m(z,"sm_mhz"):.0f} / {m(r,"sm_mhz"):.0f} | {"|".join(sorted({x["reasons"] for x in R[r]}))} |')
print('\nData cost per bit moved (r50 minus zero, board), pJ/bit:')
for p in PATHS:
    db, dm, gz, gr = out[p]; print(f'  {p}: {db / (gr * 8e9) * 1e12:.2f} pJ/bit board, {dm / (gr * 8e9) * 1e12:.2f} pJ/bit HBM rail')
for f in sorted(glob.glob(os.path.join(D, 'ncu_*.txt'))):
    t = open(f).read(); vals = {}
    for line in t.splitlines():
        for k in ('dram__bytes_read.sum', 'dram__bytes_write.sum', 'lts__t_bytes.sum', 'gpu__time_duration.sum'):
            if k in line: vals[k] = ' '.join(line.split()[-2:])
    once = [l for l in t.splitlines() if l.startswith('once')]
    print(os.path.basename(f), vals, once[0] if once else '', 'ERR' if 'ERR' in t or 'rror' in t else '')
if F:
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    os.makedirs(F, exist_ok=True)
    lab = {'pf': 'HBM→L2\n(prefetch)', 'tma': 'HBM→smem\n(TMA)', 'ldg': 'HBM→regs\n(LDG)', 'ldg148': 'LDG\n148 SMs', 'ldg74': 'LDG\n74 SMs',
           'ldg37': 'LDG\n37 SMs', 'l2': 'L2→regs\n(no HBM)'}
    fig, ax = plt.subplots(figsize=(8, 3.6)); x = np.arange(len(PATHS)); w = 0.38
    b1 = [out[p][0] for p in PATHS]; b2 = [out[p][1] for p in PATHS]
    ax.bar(x - w / 2, b1, w, color='#0072B2', label='board'); ax.bar(x + w / 2, b2, w, color='#E69F00', label='HBM rail')
    # pf: timed rate counts every prefetch issued; ncu shows only part reaches DRAM, so scale by dram bytes / buffer bytes
    def pf_scale():
        try:
            t = open(os.path.join(D, 'ncu_pf_r50.txt')).read().split('dram__bytes_read.sum')[1].split()[:2]
            return float(t[1]) * {'Gbyte': 1e9, 'Mbyte': 1e6}[t[0]] / (8 << 30)
        except Exception: return float('nan')
    for i, p in enumerate(PATHS):
        capped = any(x['reasons'] != '0x0' for x in R[(p, 'r50')])
        if capped: ax.bar(i - w / 2, b1[i], w, fill=False, hatch='///', edgecolor='white', lw=0)
        r = out[p][3] * (pf_scale() if p == 'pf' else 1)
        ax.text(i, max(b1[i], b2[i]) + 5, f'{r/1000:.1f} TB/s' + (' DRAM' if p == 'pf' else '') + ('\ncapped' if capped else ''), ha='center', fontsize=7, color='0.35')
    ax.set_xticks(x); ax.set_xticklabels([lab[p] for p in PATHS], fontsize=8); ax.set_ylabel('random minus zero data (W)')
    ax.spines[['top', 'right']].set_visible(False); ax.legend(frameon=False, fontsize=8)
    ax.set_title('Extra power of random data, by how far the data travels (hatched: at the 1000 W cap, a lower bound)', fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(F, 'stage_split.png'), dpi=160); print('wrote', F)
