"""Analysis of job e2368 (E2 flip-k and lanes, E3 compressibility + ncu bytes, E6 NVLink, E8 heat soak).
python -I toggle/e2368_analyze.py <job id> <fig dir>"""
import sys, os, csv, glob, re
from collections import defaultdict
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

J, O = sys.argv[1], sys.argv[2]; os.makedirs(O, exist_ok=True)
DD = '/scratch/garv901/b200pl/data'
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})

def load(f):
    R = defaultdict(list)
    if os.path.exists(f):
        for r in csv.DictReader(open(f)):
            if r['op'] == 'idle': continue
            if float(r['board_w']) > 1100:   # impossible under the 1000 W cap: NVML glitch sample (HBM rail reads ~15 W too)
                print(f'dropped glitch row: {os.path.basename(f)} pass {r["pass"]} {r["op"]} {r["pat"]} board {r["board_w"]} HBM {r["pm_w"]}'); continue
            R[(r['op'], r['pat'])].append(r)
    return R
def m(R, k, c):
    v = R.get(k); return float(np.mean([float(x[c]) for x in v])) if v else float('nan')
def sd(R, k, c):
    v = R.get(k); return float(np.std([float(x[c]) for x in v], ddof=1)) if v and len(v) > 1 else float('nan')

# ---------------- E2 ----------------
R = load(f'{DD}/e2_{J}/flip.csv')
if R:
    print('# E2: flip the low k bits of every byte at each 32 B sector boundary\n')
    print('| op | k | tog32 | board W fk | board W ck | fk - ck board | HBM W fk | HBM W ck | fk - ck HBM | sd HBM fk |')
    print('|---|---|---|---|---|---|---|---|---|---|')
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ks = np.arange(1, 9); dbi = np.minimum(ks, 9 - ks)
    for op, col in (('read', '#0072B2'), ('write', '#D55E00')):
        dh = np.array([m(R, (op, f'fk{k}'), 'pm_w') - m(R, (op, f'ck{k}'), 'pm_w') for k in ks])
        db = np.array([m(R, (op, f'fk{k}'), 'board_w') - m(R, (op, f'ck{k}'), 'board_w') for k in ks])
        for k, a, b in zip(ks, dh, db):
            f, c = (op, f'fk{k}'), (op, f'ck{k}')
            print(f'| {op} | {k} | {m(R,f,"tog_lag32"):.3f} | {m(R,f,"board_w"):.1f} | {m(R,c,"board_w"):.1f} | {b:+.1f} | '
                  f'{m(R,f,"pm_w"):.1f} | {m(R,c,"pm_w"):.1f} | {a:+.1f} | {sd(R,f,"pm_w"):.1f} |')
        g = db - dh
        for y, a in ((dh, ax[0]), (g, ax[1])):
            A = np.c_[np.ones(8), ks, dbi]; cf, *_ = np.linalg.lstsq(A, y, rcond=None)
            A1 = np.c_[np.ones(8), ks]; c1, *_ = np.linalg.lstsq(A1, y, rcond=None)
            r3, r1 = np.sqrt(np.mean((A @ cf - y) ** 2)), np.sqrt(np.mean((A1 @ c1 - y) ** 2))
            print(f'fit {op} {"HBM rail" if a is ax[0] else "GPU side"}: P = {cf[0]:.1f} + {cf[1]:.1f} k + {cf[2]:.1f} min(k, 9-k)  '
                  f'rmse {r3:.1f} W (straight line in k: rmse {r1:.1f} W)')
            a.plot(ks, y, 'o', color=col, label=f'{op}')
            a.plot(ks, A @ cf, '-', color=col, lw=1, alpha=0.6)
    ax[0].set_ylabel('HBM rail: flipping minus constant (W)')
    ax[0].set_title('HBM rail: rises with every bit flipped', fontsize=10)
    ax[1].set_ylabel('GPU side (board - HBM rail):\nflipping minus constant (W)')
    ax[1].set_title('GPU side: peaks at 4 flips per byte, like DBI\n(lines: fit a + b k + c min(k, 9-k))', fontsize=10)
    for a in ax:
        a.set_xlabel('bits flipped per byte at each 32 B sector boundary (k)'); a.axvline(4.5, color='0.8', ls=':', lw=1)
    ax[1].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(f'{O}/e2_flip_k.png', dpi=160); plt.close(fig)
    print('\n| op | lanes flipping (of 32) | tog32 | board W vs zero | HBM W vs zero |')
    print('|---|---|---|---|---|')
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    for op, col in (('read', '#0072B2'), ('write', '#D55E00')):
        xs, ys = [], []
        for p, n in (('zero', 0), ('ln1', 1), ('ln4', 4), ('ln8', 8), ('ln8s', 8), ('ln16', 16), ('ln16s', 16), ('alt32', 32)):
            dbw = m(R, (op, p), 'board_w') - m(R, (op, 'zero'), 'board_w'); dhw = m(R, (op, p), 'pm_w') - m(R, (op, 'zero'), 'pm_w')
            print(f'| {op} | {n}{" (spread)" if p.endswith("s") else ""} | {m(R,(op,p),"tog_lag32"):.3f} | {dbw:+.1f} | {dhw:+.1f} |')
            if not p.endswith('s'): xs.append(n); ys.append(dhw)
            else: ax.plot([n], [dhw], 's', mfc='none', mec=col)
        ax.plot(xs, ys, 'o-', color=col, label=f'HBM {op} (first n lanes)')
    ax.set_xlabel('byte lanes of the 32 B sector that flip all 8 bits'); ax.set_ylabel('HBM rail vs zero (W)')
    ax.set_title('Lane count (squares: lanes spread out)', fontsize=10); ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(f'{O}/e2_lanes.png', dpi=160); plt.close(fig)

# ---------------- E3 ----------------
Pp, Pc = load(f'{DD}/e3_{J}/plain.csv'), load(f'{DD}/e3_{J}/comp.csv')
def ncu(f):
    """ncu --csv output: per kernel launch, metric values; returns list of (kernel, {metric: value}) in launch order."""
    if not os.path.exists(f): return []
    rows = [r for r in csv.reader(open(f)) if r]
    hi = next((i for i, r in enumerate(rows) if 'Metric Name' in r), None)
    if hi is None: return []
    h = rows[hi]; out = defaultdict(dict); order = []
    for r in rows[hi + 1:]:
        if len(r) != len(h): continue
        d = dict(zip(h, r)); key = d['ID']
        if key not in out: order.append((key, d['Kernel Name']))
        try: out[key][d['Metric Name']] = float(d['Metric Value'].replace(',', ''))
        except ValueError: pass
    return [(kn, out[k]) for k, kn in order]
if Pp:
    pats = ['zero', 'zl25', 'zl50', 'zl75', 'zl90', 'lb1', 'lb2', 'lb4', 'lb6', 'c55', 'alt32', 'bf16n', 'r50']
    nc = {c: ncu(f'{DD}/e3_{J}/ncu_comp{c}.csv') for c in (0, 1)}
    # ONESHOT order: idle, then for each op in (read, write), each pattern: one kernel (pass 0 only)
    def nmap(c):
        L = nc[c]; i = 0; M = {}
        for op in ('read', 'write'):
            for p in pats:
                if i < len(L): M[(op, p)] = L[i][1]; i += 1
        return M
    N0, N1 = nmap(0), nmap(1)
    NB = 8 << 30
    print('\n# E3: compressibility sweep, plain vs compressible memory\n')
    print('| op | pattern | plain GB/s | comp GB/s | plain board W | comp board W | plain HBM W | comp HBM W | DRAM bytes / logical (comp) | comp physical GB/s |')
    print('|---|---|---|---|---|---|---|---|---|---|')
    fit = {'read': [], 'write': []}
    for op in ('read', 'write'):
        key = 'dram__bytes_read.sum' if op == 'read' else 'dram__bytes_write.sum'
        for p in pats:
            k = (op, p)
            ratio = N1.get(k, {}).get(key, float('nan')) / NB
            ratio0 = N0.get(k, {}).get(key, float('nan')) / NB
            gb_c, gb_p = m(Pc, k, 'gbps'), m(Pp, k, 'gbps')
            phys = gb_c * ratio
            if p.startswith('zl') or p == 'r50': fit[op].append((phys, m(Pc, k, 'pm_w')))
            print(f'| {op} | {p} | {gb_p:.0f} | {gb_c:.0f} | {m(Pp,k,"board_w"):.0f} | {m(Pc,k,"board_w"):.0f} | {m(Pp,k,"pm_w"):.0f} | '
                  f'{m(Pc,k,"pm_w"):.0f} | {ratio:.3f} (plain {ratio0:.3f}) | {phys:.0f} |')
    for op, pts in fit.items():
        x, y = np.array(pts).T; c = np.polyfit(x, y, 1)
        print(f'{op}: comp HBM rail vs physical GB/s over zl25-zl90 + r50: {c[0]*1000/8:.2f} pJ/bit, intercept {c[1]:.0f} W')
    ex = sorted({mm for d in N1.values() for mm in d})
    print('\nncu metrics collected:', ex)
    for op in ('read', 'write'):
        for p in pats:
            d = N1.get((op, p), {})
            extra = {kk: v for kk, v in d.items() if 'comp' in kk}
            if extra: print(op, p, extra)

# ---------------- E6 ----------------
R6 = load(f'{DD}/e6_{J}/p2p.csv')
if R6:
    print('\n# E6: NVLink peer copies (GPU 0 -> GPU 1 memory: p2pw = cudaMemcpyPeer, p2pr = GPU 0 kernel reads GPU 1 memory)\n')
    print('| op | pattern | GB/s | GPU0 board W | GPU1 board W | sum vs zero | GPU0 HBM W |')
    print('|---|---|---|---|---|---|---|')
    for op in ('p2pw', 'p2pr'):
        z = m(R6, (op, 'zero'), 'board_w') + m(R6, (op, 'zero'), 'peer_w')
        for p in ('zero', 'ones', 'c55', 'alt32', 'r12', 'r88', 'bf16n', 'r50'):
            k = (op, p); s = m(R6, k, 'board_w') + m(R6, k, 'peer_w')
            print(f'| {op} | {p} | {m(R6,k,"gbps"):.0f} | {m(R6,k,"board_w"):.1f} | {m(R6,k,"peer_w"):.1f} | {s - z:+.1f} | {m(R6,k,"pm_w"):.1f} |')

# ---------------- E8 ----------------
tr = []
for ph in ('zero0', 'hot', 'zero1'):
    f = f'{DD}/e8_{J}/trace_{ph}.csv'
    if os.path.exists(f):
        for r in csv.DictReader(open(f)): r['phase'] = ph; tr.append(r)
if tr:
    t = np.array([float(r['t']) for r in tr]); t -= t[0]
    pg = np.array([float(r['pg_w']) for r in tr]); pm = np.array([float(r['pm_w']) for r in tr])
    tg = np.array([float(r['tg']) for r in tr]); tm = np.array([float(r['tm']) for r in tr]); sm = np.array([float(r['sm']) for r in tr])
    ph = np.array([r['phase'] for r in tr]); rs = sorted({r['reasons'] for r in tr})
    print('\n# E8: heat soak (read zero 120 s, read r12 600 s, read zero 300 s); clock reasons seen:', rs, '\n')
    print('| phase | window | board W | HBM W | GPU C | HBM C | SM MHz |')
    print('|---|---|---|---|---|---|---|')
    for p in ('zero0', 'hot', 'zero1'):
        idx = np.where(ph == p)[0]; tt = t[idx] - t[idx][0]
        for lab, sel in (('first 10 s', tt < 10), ('last 10 s', tt > tt[-1] - 10)):
            j = idx[sel]
            print(f'| {p} | {lab} | {pg[j].mean():.1f} | {pm[j].mean():.1f} | {tg[j].mean():.1f} | {tm[j].mean():.1f} | {sm[j].mean():.0f} |')
    for p in ('hot', 'zero1'):
        idx = np.where(ph == p)[0]; idx = idx[t[idx] - t[idx][0] > 15]
        A = np.c_[np.ones(len(idx)), tg[idx]]; c, *_ = np.linalg.lstsq(A, pg[idx], rcond=None)
        A2 = np.c_[np.ones(len(idx)), tm[idx]]; c2, *_ = np.linalg.lstsq(A2, pm[idx], rcond=None)
        print(f'{p}: board W vs GPU temp slope {c[1]:+.2f} W/C over {tg[idx].min():.0f}-{tg[idx].max():.0f} C; '
              f'HBM W vs HBM temp slope {c2[1]:+.2f} W/C over {tm[idx].min():.0f}-{tm[idx].max():.0f} C')
    fig, ax = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
    k = max(1, len(t) // 3000)
    ax[0].plot(t[::k], pg[::k], lw=0.6, color='#0072B2', label='board'); ax[0].plot(t[::k], pm[::k], lw=0.8, color='#D55E00', label='HBM rail')
    ax[0].set_ylabel('W'); ax[0].legend(frameon=False, fontsize=8)
    ax[1].plot(t[::k], tg[::k], color='#0072B2', label='GPU'); ax[1].plot(t[::k], tm[::k], color='#D55E00', label='HBM'); ax[1].set_ylabel('C')
    ax[1].set_xlabel('s'); ax[1].legend(frameon=False, fontsize=8)
    for a in ax:
        for p in ('hot', 'zero1'):
            a.axvline(t[np.where(ph == p)[0][0]], color='0.6', ls=':', lw=1)
    ax[0].set_title('Read zero 120 s | read random (p = 1/8) 600 s | read zero 300 s', fontsize=10)
    fig.tight_layout(); fig.savefig(f'{O}/e8_soak.png', dpi=160); plt.close(fig)
print('\nfigures in', O)
