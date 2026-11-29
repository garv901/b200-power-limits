"""Data movement between the domains of one B200 (kernel/movers.cu, plans/data_movement_energy.md).

Sets: mvc (power against moved bytes, topology row first), mve (MMA + movers under the cap), mvb (bandwidth against SM count
and die, loaded latency), bmvref (build/burst reference for the MMA rate). JOB_MVC / JOB_MVE / JOB_MVB / JOB_BMVREF override the jobs.
Per board: medians over rounds. Tables: median [min, max] over boards. Rows with NVML 0x4 before the launch are dropped.
Usage: LM_DATA=... python analysis/data_movement.py > results/data_movement_tables.md"""
import collections, glob, json, os, sys
import numpy as np

DIRS = os.environ.get('LM_DATA', '/scratch/garv901/b200pl/data').split(':')
JOBS = dict(mvc='26107', mve='26108', mvb='26108', bmvref='26108', mvd='26113', bmvref2='26113')
FL_B = 64 * 2 * 128 * 256 * 16


def load(kind):
    jb = os.environ.get(f'JOB_{kind.upper()}', JOBS[kind]); rows = []; fk = kind.rstrip('0123456789') if kind.startswith('bmvref') else kind
    for d in DIRS:
        for f in sorted(glob.glob(f'{d}/{fk}_{jb}_r*.jsonl')):
            for l in open(f):
                r = json.loads(l)
                if r.get('mode') in ('move', 'copy') and not r['reset_ok']: continue
                r['gpu'] = r['bus'][5:7]; rows.append(r)
    if not rows: print(f'warning: no rows for {kind} job {jb}', file=sys.stderr)
    return rows


def q(v):
    v = [x for x in v if x is not None and np.isfinite(x)]
    if not v: return '-'
    m = np.median(v)
    f = (lambda x: f'{x:.0f}') if abs(m) >= 100 else (lambda x: f'{x:.1f}') if abs(m) >= 10 else (lambda x: f'{x:.3f}')
    return f'{f(m)} [{f(min(v))}, {f(max(v))}]' if len(v) > 1 else f(m)


def table(head, rows):
    print('| ' + ' | '.join(head) + ' |'); print('|' + '---|' * len(head))
    for r in rows: print('| ' + ' | '.join(str(x) for x in r) + ' |')
    print()


def path(r):
    s = r['kind']
    if r['kind'] in ('ldg', 'stg', 'tld', 'tst'): s += (' L2 ' if r['ws'] == 'l2' else ' HBM ') + r['src']
    return s


def per_board(rows, key, val):
    """{key: {gpu: median of val over rows}}"""
    g = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        v = val(r)
        if v is not None: g[key(r)][r['gpu']].append(v)
    return {k: {b: float(np.median(x)) for b, x in d.items()} for k, d in g.items()}


# ------------------------------------------------------------------ topology
def topo(rows):
    T = [r for r in rows if r.get('mode') == 'topo']
    if not T: return
    print('## Topology (one row per board, from the classification at the start of set mvc)\n')
    print('Near / far: cycles of 2 dependent cold loads to a 4 KB chunk from SMs of clock domain D0 (pass A) and D2 (pass B); ns per load = cycles / 2 / clock.')
    print('kept = share of chunks that both passes put in opposite tiers (the others are not used).\n')
    out = []
    for r in sorted(T, key=lambda r: r['gpu']):
        mhz = r['cls_mhzA']; ns = lambda c: c / 2 / mhz * 1e3
        c = collections.Counter(r['sm_die'])
        out.append([r['gpu'], r['dom_variant'], ''.join(map(str, r['dom_die'])), f"{c[0]} / {c[1]}", f"{r['cls_nX']} / {r['cls_nY']}", f"{r['cls_agreeB']:.4f}",
                    f"{ns(r['cls_near_cyc']):.0f} / {ns(r['cls_far_cyc']):.0f}", f"{ns(r.get('cls_nearB_cyc', np.nan)):.0f} / {ns(r.get('cls_farB_cyc', np.nan)):.0f}",
                    f"{r['gran_mixed_4k']} / {r['gran_agree_4k']}"])
    table(['GPU', 'map', 'die of D0..D7 (0 = die of D0)', 'SMs die X / Y', 'chunks X / Y', 'kept', 'pass A near / far ns', 'pass B near / far ns', '4 KB chunks mixed / agree of 4096 (512 B probe)'], out)
    # clusters against clock domains
    from_doms = {}
    out = []
    for r in sorted(T, key=lambda r: r['gpu']):
        sd = dict(zip(r['sm_ids'], r['sm_die']))
        for k, v in r['clusters'].items():
            gs = v.get('groups', [])
            onedie = sum(1 for g in gs if len({sd.get(s) for s in g}) == 1)
            out.append([r['gpu'], k, v['ncl'], f'{onedie} / {len(gs)}'])
    table(['GPU', 'cluster size', 'max active clusters', 'clusters on one die'], out)
    # chase curves
    print('### Pointer chase (one SM, 128 B lines of chunks of one die, warm), ns per load\n')
    cur = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in T:
        for c in r['chase']: cur[(c['sm_die'], c['far'])][c['mb']].append(c['ns'])
    mbs = sorted({m for d in cur.values() for m in d})
    table(['SM die', 'data'] + [f'{m:g} MB' for m in mbs],
          [[('X' if k[0] == 0 else 'Y'), ('far' if k[1] else 'near')] + [q(cur[k][m]) for m in mbs] for k in sorted(cur)])


# ------------------------------------------------------------------ C: pJ/B
def energy(rows):
    R = [r for r in rows if r.get('mode') == 'move']
    if not R: return
    print('## C. Board power against moved bytes (below the cap; rows with 0x4 in the window are not used)\n')
    idle = per_board([r for r in R if r['kind'] == 'none'], lambda r: 0, lambda r: r['P_W']).get(0, {})
    print(f"Idle (148 CTAs, no movers): {q(list(idle.values()))} W.\n")
    print('pJ/B = slope of a least-squares line P = P0 + e x GB/s over the 5 rates (duty 10-100 %), per board. P0 = intercept.')
    print('max GB/s = rate at duty 100. Bytes: bytes read (loads) or written (stores) by the SMs.\n')
    out = []
    keys = sorted({(path(r), r['fill']) for r in R if r['kind'] != 'none'})
    for p, f in keys:
        sub = [r for r in R if path(r) == p and r['fill'] == f]
        e, p0, mx, pmx, r2, s4 = [], [], [], [], [], []
        for b in sorted({r['gpu'] for r in sub}):
            s = [r for r in sub if r['gpu'] == b and r['share4'] == 0]
            if len({r['duty'] for r in s}) < 3: continue
            x = np.array([r['GBps'] for r in s]); y = np.array([r['P_W'] for r in s])
            A = np.vstack([x, np.ones_like(x)]).T; (k, c), *_ = np.linalg.lstsq(A, y, rcond=None)
            e.append(k * 1e3); p0.append(c); r2.append(1 - ((y - A @ [k, c]) ** 2).sum() / ((y - y.mean()) ** 2).sum())
            full = [r for r in sub if r['gpu'] == b and r['duty'] == 100]
            if full: mx.append(np.median([r['GBps'] for r in full])); pmx.append(np.median([r['P_W'] for r in full])); s4.append(np.median([r['share4'] for r in full]))
        out.append([p, f, q(e), q(p0), q(r2), q(mx), q(pmx), q(s4)])
    table(['path', 'fill', 'pJ/B', 'P0 W', 'R^2', 'max GB/s', 'P at max W', '0x4 share at max'], out)
    # cross-die cost
    print('### Cross-die cost: pJ/B(far) - pJ/B(near), per board, fill urand\n')
    out = []
    for base in ('ldg HBM', 'stg HBM', 'tld HBM', 'tst HBM', 'ldg L2'):
        d = {}
        for s in ('near', 'far', 'mix'):
            sub = [r for r in R if path(r) == f'{base} {s}' and r['fill'] == 'urand' and r['share4'] == 0]
            for b in {r['gpu'] for r in sub}:
                ss = [r for r in sub if r['gpu'] == b]
                if len({r['duty'] for r in ss}) < 3: continue
                x = np.array([r['GBps'] for r in ss]); y = np.array([r['P_W'] for r in ss])
                d.setdefault(s, {})[b] = np.polyfit(x, y, 1)[0] * 1e3
        if 'near' in d and 'far' in d:
            bs = sorted(set(d['near']) & set(d['far']))
            out.append([base, q([d['near'][b] for b in bs]), q([d['far'][b] for b in bs]), q([d['far'][b] - d['near'][b] for b in bs]),
                        q([d['mix'][b] - d['near'][b] for b in bs if b in d.get('mix', {})])])
    table(['path', 'near pJ/B', 'far pJ/B', 'far - near', 'mix - near'], out)


# ------------------------------------------------------------------ E
def mma(rows, ref):
    R = [r for r in rows if r.get('mode') == 'move']
    if not R: return
    print('## E. MMA + movers under the cap\n')
    print('rate = MMA TFLOP/s / base TFLOP/s of the same layout (no movers), same board and data. cap part = (1 + gain urand) / (1 + gain zero) - 1, gain = rate - 1.\n')
    def lay(r): return r['name'].replace('mve_', '')
    base = per_board([r for r in R if r['name'] == 'mve_base'], lambda r: (r['hsm'], r['data']), lambda r: r['TFLOPs'])
    def key(r): return (lay(r), path(r) if r['kind'] != 'none' else 'none', r['duty'], r['msm'], r['hsm'])
    vals = per_board([r for r in R], lambda r: key(r) + (r['data'],), lambda r: r['TFLOPs'])
    gbs = per_board(R, lambda r: key(r) + (r['data'],), lambda r: r['GBps'])
    mhz = per_board(R, lambda r: key(r) + (r['data'],), lambda r: r['mhz_mma'])
    mx = per_board(R, lambda r: key(r) + (r['data'],), lambda r: r['mhz_X'])
    my = per_board(R, lambda r: key(r) + (r['data'],), lambda r: r['mhz_Y'])
    pw = per_board(R, lambda r: key(r) + (r['data'],), lambda r: r['P_W'])
    out = []
    for k in sorted({key(r) for r in R}):
        u, z = vals.get(k + ('urand',), {}), vals.get(k + ('zero',), {})
        bu, bz = base.get((k[4], 'urand'), {}), base.get((k[4], 'zero'), {})
        ru = {b: u[b] / bu[b] for b in u if b in bu}; rz = {b: z[b] / bz[b] for b in z if b in bz}
        cp = [(ru[b]) / (rz[b]) - 1 for b in ru if b in rz]
        out.append([k[0], k[1], k[2], k[4], k[3], q(list(u.values())), q(list(ru.values())), q(list(rz.values())), q(cp),
                    q(list(gbs.get(k + ('urand',), {}).values())), q(list(mhz.get(k + ('urand',), {}).values())),
                    q([mx.get(k + ('urand',), {}).get(b, np.nan) - my.get(k + ('urand',), {}).get(b, np.nan) for b in u]),
                    q(list(pw.get(k + ('urand',), {}).values()))])
    table(['layout', 'path', 'duty', 'MMA SMs', 'mover SMs', 'TFLOP/s urand', 'rate urand', 'rate zero', 'cap part', 'GB/s urand', 'MMA MHz urand', 'MHz die X - Y', 'P W'], out)


# ------------------------------------------------------------------ B and latency
def scaling(rows):
    R = [r for r in rows if r.get('mode') == 'move' and r['name'] == 'mvb']
    if R:
        print('## B. HBM read rate against SM count and die\n')
        g = per_board(R, lambda r: (r['kind'], r['src'], r['msm']), lambda r: r['GBps'])
        order = ['cntX.9', 'cntX.18', 'cntX.35', 'cntX.70', 'cntY.9', 'cntY.18', 'cntY.35', 'cntY.70', 'cntY.78', 'cnt.8', 'cnt.16', 'cnt.37', 'cnt.74', 'all']
        out = []
        for k in ('ldg', 'tld'):
            for s in ('near', 'far'):
                out.append([k, s] + [q(list(g.get((k, s, m), {}).values())) for m in order])
        table(['kind', 'data'] + order, out)
    L = [r for r in rows if r.get('mode') == 'move' and r['name'] == 'mvb_lat']
    if L:
        print('## A2. Loaded latency: one SM of D0 (die X) chases cold chunks (2 dependent loads), ns per load, while the other 147 SMs read\n')
        g = per_board(L, lambda r: (r['lat'], path(r) if r['kind'] != 'none' else 'none', r['duty']), lambda r: r['lat_ns'])
        gb = per_board(L, lambda r: (r['lat'], path(r) if r['kind'] != 'none' else 'none', r['duty']), lambda r: r['GBps'])
        table(['probe data', 'background', 'duty', 'latency ns', 'background GB/s'],
              [[k[0], k[1], k[2], q(list(v.values())), q(list(gb[k].values()))] for k, v in sorted(g.items())])


def burstref(B, E):
    """MMA loop A/B: TFLOP/s per MHz per SM. burst: batches of the H2000 phase / 2 s, clock = time mean of the all-SM trace over the phase."""
    if not B: return
    import os
    a = collections.defaultdict(list)
    for r in B:
        if not r['reset_ok']: continue
        p = r['trace'] if os.path.exists(r['trace']) else os.path.join(os.path.dirname(r['trace']), os.path.basename(r['trace']))
        tr = np.fromfile(p, dtype=np.float32).reshape(9, 2, r['nbin']); t = (np.arange(r['nbin']) + 0.5) * r['bin_us'] * 1e-3
        c = tr[8, 0][(t >= 50) & (t < 2050)]; c = c[c > 0].mean()
        a[(r['gpu'], r['data'])].append(r['ph_batches'][1] * FL_B / 2.0 / 1e12 / c / 148)
    m = per_board([r for r in E if r.get('name') == 'mve_base' and r['hsm'] == 'all'], lambda r: r['data'], lambda r: r['TFLOPs'] / r['mhz_mma'] / 148)
    print('### MMA loop A/B (codegen check): movers.cu / build/burst, TFLOP/s per MHz per SM, 148 MMA SMs, no movers\n')
    out = []
    for d in ('urand', 'zero'):
        rr = [m[d][b] / np.median(a[(b, d)]) for b in m.get(d, {}) if (b, d) in a]
        out.append([d, q(rr)])
    table(['data', 'ratio'], out)


def predict(C, E):
    """Does the C energy per byte predict the MMA loss under the cap? Split layout (MMA SMs do not share issue slots with movers;
    rate zero = 1 on all rows). Mover watts W = e(path, fill urand) x GB/s of the row. Fit loss = 1 - rate = k x W through 0."""
    R = [r for r in C if r.get('mode') == 'move' and r['kind'] != 'none' and r['fill'] == 'urand' and r['share4'] == 0]
    e = {}
    for pth in {path(r) for r in R}:
        v = []
        for b in {r['gpu'] for r in R}:
            s = [r for r in R if path(r) == pth and r['gpu'] == b]
            if len({r['duty'] for r in s}) >= 3: v.append(np.polyfit([r['GBps'] for r in s], [r['P_W'] for r in s], 1)[0])
        e[pth] = float(np.median(v))
    S = [r for r in E if r.get('name') == 'mve_split' and r['data'] == 'urand']
    base = per_board([r for r in E if r.get('name') == 'mve_base' and r['hsm'] == 'cnt.112' and r['data'] == 'urand'], lambda r: 0, lambda r: r['TFLOPs'])[0]
    tf = per_board(S, lambda r: (path(r), r['duty']), lambda r: r['TFLOPs']); gb = per_board(S, lambda r: (path(r), r['duty']), lambda r: r['GBps'])
    rows = []
    for k in sorted(tf):
        bs = [b for b in tf[k] if b in base]
        rows.append((k, [e[k[0]] * gb[k][b] for b in bs], [1 - tf[k][b] / base[b] for b in bs]))
    w = np.array([x for _, ws, _ in rows for x in ws]); l = np.array([x for _, _, ls in rows for x in ls])
    kf = (w * l).sum() / (w * w).sum(); r2 = 1 - ((l - kf * w) ** 2).sum() / ((l - l.mean()) ** 2).sum()
    print('## E against C: MMA loss predicted by mover watts (split layout, 112 MMA SMs, urand)\n')
    print(f'Fit over all rows and boards: loss = {kf * 100:.4f} % per W x W_mover, R^2 = {r2:.2f} (n = {len(w)}).\n')
    table(['path', 'duty', 'pJ/B (C)', 'mover W = pJ/B x GB/s', 'MMA loss', 'predicted loss'],
          [[k[0], k[1], f'{e[k[0]] * 1e3:.1f}', q(ws), q(ls), q([kf * x for x in ws])] for k, ws, ls in rows])


def clock_follow(E):
    """D: which clock each path follows. Split rows (movers on 36 SMs): urand MMA lowers the clock of all SMs (cap), zero MMA does not.
    s = log(GB/s urand / GB/s zero) / log(MHz urand / MHz zero), MHz = clock of the mover SMs. s = 1: rate follows the SM clock; 0: does not."""
    R = [r for r in E if r.get('name') == 'mve_split']
    if not R: return
    key = lambda r: (path(r), r['duty'])
    gu = per_board([r for r in R if r['data'] == 'urand'], key, lambda r: r['GBps']); gz = per_board([r for r in R if r['data'] == 'zero'], key, lambda r: r['GBps'])
    mu = per_board([r for r in R if r['data'] == 'urand'], key, lambda r: r['mhz_mv']); mz = per_board([r for r in R if r['data'] == 'zero'], key, lambda r: r['mhz_mv'])
    out = []
    for k in sorted(gu):
        bs = [b for b in gu[k] if b in gz.get(k, {})]
        sv = [np.log(gu[k][b] / gz[k][b]) / np.log(mu[k][b] / mz[k][b]) for b in bs if abs(np.log(mu[k][b] / mz[k][b])) > 0.02]
        out.append([k[0], k[1], q([mu[k][b] / mz[k][b] for b in bs]), q([gu[k][b] / gz[k][b] for b in bs]), q(sv)])
    print('## D. Which clock each path follows (split rows: mover rate with urand MMA (cap) against zero MMA (no cap))\n')
    table(['path', 'duty', 'mover clock ratio', 'mover GB/s ratio', 's'], out)


def path2(r):
    k = r['kind']
    if k == 'dsm': return f"DSMEM cl{r['cl']}"
    if k == 'mc': return f"TMA multicast cl{r['cl']} (HBM near)"
    if k == 'hld': return f"zero-copy host load, SMs {r['msm']}"
    if k == 'tld' and r.get('cl', 1) > 1: return f"TMA HBM near, cl{r['cl']} launch"
    return path(r)


def round2(R):
    """Set mvd (job JOB_MVD): DSMEM, multicast, PCIe, A3, A4, E for the new paths, F."""
    if not R: return
    print('# Round 2 (set mvd)\n')
    M = [r for r in R if r.get('mode') == 'move' and r['name'] == 'mvd_c']
    if M:
        print('## C2. Board power against bytes: DSMEM, multicast, host loads\n')
        print('Bytes: DSMEM = bytes read from the peer CTA; multicast = bytes landed in SMEM (HBM bytes = landed / cl); host = bytes read over PCIe.\n')
        out = []
        for pth, f in sorted({(path2(r), r['fill']) for r in M}):
            sub = [r for r in M if path2(r) == pth and r['fill'] == f]; e, p0, mx, pm = [], [], [], []
            for b in sorted({r['gpu'] for r in sub}):
                ss = [r for r in sub if r['gpu'] == b and r['share4'] == 0]
                if len({r['duty'] for r in ss}) >= 3:
                    k, c0 = np.polyfit([r['GBps'] for r in ss], [r['P_W'] for r in ss], 1); e.append(k * 1e3); p0.append(c0)
                fu = [r for r in sub if r['gpu'] == b and r['duty'] == 100]
                if fu: mx.append(np.median([r['GBps'] for r in fu])); pm.append(np.median([r['P_W'] for r in fu]))
            out.append([pth, f, q(e), q(p0), q(mx), q(pm), q([r['grid'] for r in sub])])
        table(['path', 'fill', 'pJ/B', 'P0 W', 'max GB/s', 'P at max W', 'CTAs'], out)
    Cp = [r for r in R if r.get('mode') == 'copy']
    if Cp:
        print('## PCIe copy engine (cudaMemcpyAsync 256 MB, pinned host buffer)\n')
        g = per_board(Cp, lambda r: r['kind'], lambda r: r['GBps']); w = per_board(Cp, lambda r: r['kind'], lambda r: r['P_W'])
        table(['kind', 'GB/s', 'P W'], [[k, q(list(g[k].values())), q(list(w[k].values()))] for k in sorted(g)])
    L = [r for r in R if r.get('mode') == 'move' and r['name'] == 'mvd_lat']
    if L:
        print('## A4. Latency from each die (one SM, 2 dependent cold loads, ns per load)\n')
        g = per_board(L, lambda r: (r['latsm'], r['lat'], r['kind']), lambda r: r['lat_ns'])
        table(['probe SM die', 'data', 'background', 'ns'], [[k[0], k[1], 'host loads on all SMs' if k[2] == 'hld' else 'none', q(list(v.values()))] for k, v in sorted(g.items())])
    P = [r for r in R if r.get('mode') == 'repl']
    if P:
        print('## A3. Remote-line copies in the local L2: pointer chase from the first SM of die X, ns per load\n')
        print('warm: none = cold (L2 flushed); self = the probe SM read the set before; otherX = another SM of die X (other clock domain); Y = an SM of die Y.\n')
        g = collections.defaultdict(lambda: collections.defaultdict(list))
        for r in P:
            for c in r['cases']: g[(c['far'], c['warm'], c['mb'])]['p1'].append(c['pass1_ns']); g[(c['far'], c['warm'], c['mb'])]['p2'].append(c['pass2_ns'])
        table(['data', 'warm', 'set MB', 'pass 1 ns', 'pass 2 ns'], [['far' if k[0] else 'near', k[1], f'{k[2]:g}', q(v['p1']), q(v['p2'])] for k, v in sorted(g.items())])
        h = collections.defaultdict(list)
        for r in P:
            for c in r['host']: h[c['die']].append(c['pass1_ns'])
        table(['SM die', 'host memory chase ns (32 MB, cold)'], [['XY'[k], q(v)] for k, v in sorted(h.items())])
    E = [r for r in R if r.get('mode') == 'move' and r['name'] == 'mvd_e']
    if E:
        print('## E2. MMA + new paths (rate = TFLOP/s / base of the same layout and launch)\n')
        bkey = lambda r: (r['hsm'], r.get('cl', 1) if r['msm'] != 'rest' else 1)
        base = per_board([r for r in E if r['kind'] == 'none'], lambda r: bkey(r) + (r['data'],), lambda r: r['TFLOPs'])
        out = []
        for k in sorted({(path2(r), r['duty'], r['hsm'], r['msm'], r.get('cl', 1)) for r in E if r['kind'] != 'none'}):
            sel = lambda d: [r for r in E if (path2(r), r['duty'], r['hsm'], r['msm'], r.get('cl', 1)) == k and r['data'] == d]
            tu = per_board(sel('urand'), lambda r: 0, lambda r: r['TFLOPs']).get(0, {}); tz = per_board(sel('zero'), lambda r: 0, lambda r: r['TFLOPs']).get(0, {})
            bk = (k[2], k[4] if k[3] != 'rest' else 1)
            bu, bz = base.get(bk + ('urand',), {}), base.get(bk + ('zero',), {})
            gbs = per_board(sel('urand'), lambda r: 0, lambda r: r['GBps']).get(0, {}); s4z = per_board(sel('zero'), lambda r: 0, lambda r: r['share4']).get(0, {})
            out.append([k[0], k[1], k[2], k[3], q([tu[b] / bu[b] for b in tu if b in bu]), q([tz[b] / bz[b] for b in tz if b in bz]), q(list(s4z.values())), q(list(gbs.values()))])
        table(['path', 'duty', 'MMA SMs', 'mover SMs', 'rate urand', 'rate zero', '0x4 share zero', 'GB/s urand'], out)
        cb = per_board([r for r in E if r['kind'] == 'none' and r['hsm'] == 'all'], lambda r: (r.get('cl', 1), r['data']), lambda r: r['TFLOPs'])
        if (2, 'urand') in cb and (1, 'urand') in cb:
            print('Cluster launch alone (cl 2, no movers) / normal launch, MMA TFLOP/s: urand ' + q([cb[(2, 'urand')][b] / cb[(1, 'urand')][b] for b in cb[(2, 'urand')] if b in cb[(1, 'urand')]])
                  + ', zero ' + q([cb[(2, 'zero')][b] / cb[(1, 'zero')][b] for b in cb.get((2, 'zero'), {}) if b in cb.get((1, 'zero'), {})]) + '\n')
    F = [r for r in R if r.get('mode') == 'move' and r['name'] == 'mvd_f']
    if F: transients(F)


def transients(F):
    """F: clock by die after the start (50 us bins). Die series = SM-count-weighted mean of the domain series of the die (row's dom_die).
    dX / dY = urand - zero (MHz), per board median over rounds."""
    import os
    W = [(0, 0.1), (0.1, 0.3), (0.3, 1), (1, 2), (2, 10), (10, 100), (400, 950)]
    vals = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in F:
        p = r['trace']
        if not os.path.exists(p): continue
        tr = np.fromfile(p, dtype=np.float32).reshape(9, r['nbin']); t = (np.arange(r['nbin']) + 0.5) * r['bin_us'] * 1e-3
        dd = r['dom_die']
        for w0, w1 in W:
            m = (t >= w0) & (t < w1)
            for die in (0, 1):
                xs = [tr[d][m][tr[d][m] > 0].mean() for d in range(8) if dd[d] == die and (tr[d][m] > 0).any()]
                vals[(r['hsm'], r['kind'], r['msm'], die, (w0, w1), r['data'])][r['gpu']].append(np.mean(xs) if xs else np.nan)
    print('## F. Start dip by die (urand - zero, MHz; 50 us bins)\n')
    keys = sorted({k[:3] for k in vals})
    out = []
    for k in keys:
        for die in (0, 1):
            row = [k[0], k[1], k[2], 'XY'[die]]
            for w in W:
                u = vals.get(k + (die, w, 'urand'), {}); z = vals.get(k + (die, w, 'zero'), {})
                row.append(q([np.median(u[b]) - np.median(z[b]) for b in u if b in z]))
            out.append(row)
    table(['MMA SMs', 'mover', 'mover SMs', 'die'] + [f'{a}-{b} ms' for a, b in W], out)


if __name__ == '__main__':
    print('# Data movement tables (generated by analysis/data_movement.py)\n')
    C = load('mvc'); topo(C); energy(C)
    E = load('mve'); Bref = load('bmvref'); mma(E, Bref); burstref(Bref, E); predict(C, E); clock_follow(E)
    scaling(load('mvb'))
    R2 = load('mvd'); round2(R2)
    burstref(load('bmvref2'), [r for r in R2 if r.get('name') == 'mvd_e' and r.get('cl', 1) == 1 and r['msm'] == 'none' and r['hsm'] == 'all' and not r.update(name='mve_base')])
