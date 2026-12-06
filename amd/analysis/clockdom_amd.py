"""Tables of the MI300X clock-domain sets (build/amd/burst): amd_dom (is the XCD the clock domain?) and amd_cdx (does the cap cut reach
the XCDs that run no MFMA?). Port of analysis/clock_domains.py and the cdx part of analysis/cross_domain_*.py.
Cells are median [min, max] over GPUs of the per-GPU median over rounds.
Run: cd analysis && LM_DATA=../data JOB_AMD_DOM=<job>[,...] JOB_AMD_CDX=<job>[,...] python ../amd/analysis/clockdom_amd.py [dom] [cdx]"""
import os, sys, json, glob, collections
import numpy as np

D = os.environ.get('LM_DATA', '../data')


def load(name, jobs):
    R = []
    for j in jobs.split(','):
        for f in sorted(glob.glob(os.path.join(D, f'amd_{name}_{j}_r*.jsonl'))):
            cfg = [l.split() for l in open(f[:-6] + '.cfg') if l.strip() and not l.startswith('#')]   # row idx = config line (burst rows have no arm key)
            for l in open(f):
                if not l.strip(): continue
                r = json.loads(l); kv = dict(t.split('=', 1) for t in cfg[r['idx']] if '=' in t)
                R.append(dict(r, _job=j, arm=kv.get('arm', r['name'])))
    return R


def trace(r):   # [9 series: XCD 0-7, all][2: clock MHz, ruler FMA per us][nbin]
    p = r['trace']
    if not os.path.exists(p): p = os.path.join(os.environ.get('LM_TRACES', os.path.join(D, 'traces')), r['_job'], os.path.basename(p))
    return np.fromfile(p, np.float32).reshape(9, 2, r['nbin'])


def cell(v, f='{:.0f}'):
    v = [x for x in v if x == x]
    if not v: return '-'
    if len(v) == 1: return f.format(v[0])
    return f'{f.format(np.median(v))} [{f.format(min(v))}, {f.format(max(v))}]'


def over_gpus(X, fn):   # per-GPU median over rows, then the list over GPUs
    g = collections.defaultdict(list)
    for r in X: g[r['gpu_id']].append(fn(r))
    return [float(np.nanmedian(v)) for _, v in sorted(g.items())]


def health(R):
    bad = [r for r in R if not r['reset_ok'] or r['placement_errors']]
    print(f'{len(R)} rows, GPUs {sorted({r["gpu_id"] for r in R})}; rows with reset 0x4 or placement errors: {len(bad)}')


def cuw(r):   # cu_win -> arrays (cu, xcd, slot, MHz, fma/us)
    a = np.array(r['cu_win'], float)
    return a[:, 0].astype(int), a[:, 1].astype(int), a[:, 2].astype(int), a[:, 3], a[:, 4]


# ---------------------------------------------------------------- amd_dom
def dom():
    R = load('dom', os.environ.get('JOB_AMD_DOM', ''))
    if not R: return print('dom: no rows (set JOB_AMD_DOM)')
    print('# amd_dom: MFMA on one CU or on one whole XCD; clock of every CU over 300-1450 ms (cu_win)\n'); health(R)
    by = collections.defaultdict(list)
    for r in R: by[(r['arm'], r['data'])].append(r)
    idle = by[('idle', 'zero')]
    print('\n## Idle: clock of each XCD (median over its 38 CUs), MHz\n')
    print('| ' + ' | '.join(f'XCD {d}' for d in range(8)) + ' | spread (max - min) | ruler FMA per us / MHz |')
    print('|' + '---|' * 10)
    xm = lambda r, d: float(np.median(cuw(r)[3][cuw(r)[1] == d]))
    print('| ' + ' | '.join(cell(over_gpus(idle, lambda r, d=d: xm(r, d))) for d in range(8)) +
          f' | {cell(over_gpus(idle, lambda r: max(xm(r, d) for d in range(8)) - min(xm(r, d) for d in range(8))))} |'
          f' {cell(over_gpus(idle, lambda r: float(np.median(cuw(r)[4] / cuw(r)[3]))), "{:.4f}")} |')
    print('\n## MFMA on one CU (slot 0 of XCD d, zero data) or on all 38 CUs of XCD d: clock of the MFMA CUs, of the other CUs of XCD d,')
    print('## and of the other 7 XCDs (lowest and highest XCD median), MHz; change against idle in ()\n')
    print('| arm | data | MFMA CUs | MFMA CU MHz | other CUs of XCD d | other XCDs, lowest | other XCDs, highest | CUs below idle - 20 MHz outside XCD d | board W |')
    print('|---|---|---|---|---|---|---|---|---|')
    idle_cu = {}
    for r in idle:
        cu, x, s, mhz, f = cuw(r)
        for c, m in zip(cu, mhz): idle_cu.setdefault((r['gpu_id'], c), []).append(m)
    idle_cu = {k: float(np.median(v)) for k, v in idle_cu.items()}
    for kind in ('one', 'xcd'):
        for d in range(8):
            for data in ('zero', 'urand'):
                X = by.get((f'{kind}{d}', data), [])
                if not X: continue
                med = lambda r: set(r['med_sm'])
                def part(r, which):
                    cu, x, s, mhz, f = cuw(r); m = np.array([c in med(r) for c in cu])
                    if which == 'mfma': return float(np.median(mhz[m]))
                    if which == 'same': v = mhz[(x == d) & ~m]; return float(np.median(v)) if len(v) else np.nan
                    xs = [float(np.median(mhz[x == e])) for e in range(8) if e != d]
                    return min(xs) if which == 'lo' else max(xs)
                def nslow(r):
                    cu, x, s, mhz, f = cuw(r)
                    return float(sum(1 for c, xx, m in zip(cu, x, mhz) if xx != d and m < idle_cu.get((r['gpu_id'], c), m) - 20))
                print(f'| {kind}{d} | {data} | {len(X[0]["med_sm"])} | {cell(over_gpus(X, lambda r: part(r, "mfma")))} | {cell(over_gpus(X, lambda r: part(r, "same")))} |'
                      f' {cell(over_gpus(X, lambda r: part(r, "lo")))} | {cell(over_gpus(X, lambda r: part(r, "hi")))} | {cell(over_gpus(X, nslow))} | {cell(over_gpus(X, lambda r: r["P_W_counter"]))} |')

    print('\n## Whole-XCD load: clock change of each XCD against idle (MHz, median over its 38 CUs), and board power\n')
    print('| arm | data | ' + ' | '.join(f'XCD {e}' for e in range(8)) + ' | board W | PPT share | hotspot C | thermal share (socket / VR / HBM / PROCHOT) |')
    print('|---|---|' + '---|' * 12)
    thm = lambda X: ' / '.join(cell(over_gpus([r for r in X if k in r], lambda r, k=k: r[k]), '{:.2f}') for k in ('share_sthm', 'share_vrthm', 'share_hbmthm', 'share_prochot'))
    xm = lambda r, e: float(np.median(cuw(r)[3][cuw(r)[1] == e]))
    idle_x = {g: v for g, v in zip(sorted({r['gpu_id'] for r in idle}), [None] * 99)}
    for g in idle_x: idle_x[g] = [float(np.median([xm(r, e) for r in idle if r['gpu_id'] == g])) for e in range(8)]
    for d in range(8):
        for data in ('zero', 'urand'):
            X = by.get((f'xcd{d}', data), [])
            if not X: continue
            print(f'| xcd{d} | {data} | ' + ' | '.join(cell(over_gpus(X, lambda r, e=e: xm(r, e) - idle_x[r['gpu_id']][e]), '{:+.0f}') for e in range(8)) +
                  f' | {cell(over_gpus(X, lambda r: r["P_W_counter"]))} | {cell(over_gpus(X, lambda r: r["share4"]), "{:.2f}")} | {cell(over_gpus(X, lambda r: r["temp"]))} | {thm(X)} |')


# ---------------------------------------------------------------- amd_cdx
M0, M1 = 50.0, 1250.0   # M phase (ms from the launch)
WIN = [('0-0.3', M0, M0 + 0.3), ('0.3-1', M0 + 0.3, M0 + 1), ('2-10', M0 + 2, M0 + 10), ('40-400', M0 + 40, M0 + 400), ('400-1200', M0 + 400, M1),
       ('post 0-20', M1, M1 + 20), ('post 50-100', M1 + 50, M1 + 100), ('post 100-300', M1 + 100, M1 + 300)]


def wmean(tr, r, d, q, a, b):   # mean of series d, quantity q over bins whose centre lies in [a, b) ms
    bu = r['bin_us'] * 1e-3; t = (np.arange(r['nbin']) + 0.5) * bu
    v = tr[d, q][(t >= a) & (t < b)]; v = v[v > 0]
    return float(v.mean()) if len(v) else np.nan


def hl(r):   # MFMA XCDs, light XCDs (whole-XCD arms only)
    h = r['mdom']; return h, [d for d in range(8) if d not in h]


def cdx():
    R = load('cdx', os.environ.get('JOB_AMD_CDX', ''))
    if not R: return print('cdx: no rows (set JOB_AMD_CDX)')
    print('\n# amd_cdx: MFMA on all CUs of some XCDs (M phase 50-1250 ms), ruler on every CU\n'); health(R)
    by = collections.defaultdict(list)
    for r in R: by[(r['arm'], r['data'])].append(r)
    T = {}
    def tr(r):
        k = (r['_job'], r['gpu_id'], r['idx'])
        if k not in T: T[k] = trace(r)
        return T[k]
    def c_grp(r, ds, a, b, q=0): return float(np.median([wmean(tr(r), r, d, q, a, b) for d in ds])) if ds else np.nan
    arms = [a for a in ('L0', 'L1', 'L2', 'L4a', 'L4e', 'L4o', 'B0') if (a, 'urand') in by]
    print('\n## Clock of the MFMA XCDs (c_H) and the light XCDs (c_L), urand / zero, MHz (median over the XCDs of each group)\n')
    print('| arm | window | c_H urand | c_H zero | c_L urand | c_L zero | dH = c_H urand - zero | dL | k = dL / dH | PPT share (urand) |')
    print('|---|---|---|---|---|---|---|---|---|---|')
    for a in arms:
        for wn, wa, wb in WIN:
            U, Z = by[(a, 'urand')], by[(a, 'zero')]
            ch = lambda X, g: over_gpus(X, lambda r: c_grp(r, hl(r)[g], wa, wb))
            hu, hz, lu, lz = ch(U, 0), ch(Z, 0), ch(U, 1), ch(Z, 1)
            dH = [x - y for x, y in zip(hu, hz)]; dL = [x - y for x, y in zip(lu, lz)] if lu and lu[0] == lu[0] else []
            k = [l / h if abs(h) >= 40 else np.nan for l, h in zip(dL, dH)]
            print(f'| {a} | {wn} | {cell(hu)} | {cell(hz)} | {cell(lu)} | {cell(lz)} | {cell(dH)} | {cell(dL)} | {cell(k, "{:.2f}")} |'
                  f' {cell(over_gpus(U, lambda r: r["share4"]), "{:.2f}") if wn == "400-1200" else ""} |')
    print('\n## Clock of each XCD, 400-1200 ms of the M phase (MHz; * = MFMA XCD)\n')
    print('| arm | data | ' + ' | '.join(f'XCD {e}' for e in range(8)) + ' | board W |')
    print('|---|---|' + '---|' * 9)
    for a in arms + [x for x in ('S228', 'S152') if (x, 'urand') in by]:
        for data in ('urand', 'zero'):
            X = by[(a, data)]
            print(f'| {a} | {data} | ' + ' | '.join(cell(over_gpus(X, lambda r, e=e: wmean(tr(r), r, e, 0, M0 + 400, M1))) + ('*' if e in X[0]['mdom'] else '') for e in range(8)) +
                  f' | {cell(over_gpus(X, lambda r: r["P_W_counter"]))} |')
    print('\n## Light XCDs pay for the MFMA of others: ruler FMA rate on the light XCDs, urand / zero, 400-1200 ms\n')
    print('| arm | MFMA XCDs | light XCDs | ruler rate urand / zero | c_L urand - c_L zero MHz |')
    print('|---|---|---|---|---|')
    for a in arms:
        if a == 'L0': continue
        U, Z = by[(a, 'urand')], by[(a, 'zero')]
        fu = over_gpus(U, lambda r: c_grp(r, hl(r)[1], M0 + 400, M1, 1)); fz = over_gpus(Z, lambda r: c_grp(r, hl(r)[1], M0 + 400, M1, 1))
        lu = over_gpus(U, lambda r: c_grp(r, hl(r)[1], M0 + 400, M1)); lz = over_gpus(Z, lambda r: c_grp(r, hl(r)[1], M0 + 400, M1))
        print(f'| {a} | {".".join(map(str, U[0]["mdom"]))} | {8 - len(U[0]["mdom"])} | {cell([x / y for x, y in zip(fu, fz)], "{:.3f}")} | {cell([x - y for x, y in zip(lu, lz)])} |')
    print('\n## Spread over the 8 XCDs (max - min of the XCD clocks, MHz), urand\n')
    print('| arm | ' + ' | '.join(w[0] for w in WIN[:5]) + ' |')
    print('|---|' + '---|' * 5)
    for a in arms:
        U = by[(a, 'urand')]
        print(f'| {a} | ' + ' | '.join(cell(over_gpus(U, lambda r, wa=wa, wb=wb: max(wmean(tr(r), r, d, 0, wa, wb) for d in range(8)) - min(wmean(tr(r), r, d, 0, wa, wb) for d in range(8))))
                                       for _, wa, wb in WIN[:5]) + ' |')
    print('\n## Concentrated against spread: the same CU count on whole XCDs (L2, L4a) or spread over all 8 XCDs (S228, S152), urand, 400-1200 ms\n')
    print('| arm | MFMA CUs | MFMA CU clock MHz (cu_win) | idle-CU clock MHz | MFMA rate per CU / spread arm | board W |')
    print('|---|---|---|---|---|---|')
    def mfma_clk(r, med):
        cu, x, s, mhz, f = cuw(r); m = np.array([c in set(r['med_sm']) for c in cu])
        return float(np.median(mhz[m] if med else mhz[~m]))
    def rate(r): ms = set(r['med_sm']); return float(np.median([b for c, b in r['m_batches_sm'] if c in ms]))
    for a, ref in (('L2', 'S228'), ('S228', 'S228'), ('L4a', 'S152'), ('L4e', 'S152'), ('L4o', 'S152'), ('S152', 'S152')):
        U, Rf = by.get((a, 'urand'), []), by.get((ref, 'urand'), [])
        if not U or not Rf: continue
        rr = [x / y for x, y in zip(over_gpus(U, rate), over_gpus(Rf, rate))]
        print(f'| {a} | {len(U[0]["med_sm"])} | {cell(over_gpus(U, lambda r: mfma_clk(r, True)))} | {cell(over_gpus(U, lambda r: mfma_clk(r, False)))} | {cell(rr, "{:.3f}")} | {cell(over_gpus(U, lambda r: r["P_W_counter"]))} |')


if __name__ == '__main__':
    which = sys.argv[1:] or ['dom', 'cdx']
    if 'dom' in which: dom()
    if 'cdx' in which: cdx()
