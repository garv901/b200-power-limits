"""The power cap at the ridge point (B200, bf16): kernel/ridge/ridge.cu, results/ridge.md.
Arms: naive (a simple MMA issue loop) and opt (K + L + C2, the main kernel); K, L, C2, KL, KC2, LC2 = parts of opt.

Data: the rows that harness/run.sh writes (<set>_<job>_r<rank>.jsonl) in LM_DATA=<dir>[:<dir>] (default: data/).
Job: all job ids in the directory; set JOB_<SET>=<id> (for example JOB_RIDGE_ARMS=12345) to read one job only.
Row key: (board, arm, I, data, noload, set, n). Per key: median over rounds; tables give median [min, max] over boards.
All rows are used (capped rows included); share4 and the probe clock are reported.
Anchors per board and n (zero data, arm naive): BW = TB/s at I = 0, P = TFLOP/s at I = inf. R = min(I BW, P).
  cycles per 16 KB tile = n_SM x 16384 B x f / (A / I)   (f = probe clock of the row)
  cap loss = 1 - A(urand) / A(zero), same board, arm and I.
  loop alone (noload): cycles per tile = 128 k P / A, k = I / 64 MMAs per tile (= 128 k when the loop is at P).
    The line L + c k is fitted only over the k where the loop sets the rate (cycles > 1.02 x 128 k).
Usage (from analysis/):
  python3 ridge.py smoke     set ridge_smoke: anchors, naive vs opt, I = 768 check (must be <= P), noload check
  python3 ridge.py arms      sets ridge_arms (all arms, n = 148) and ridge_loop (noload; n = 96)
  python3 ridge.py high      set ridge_high: opt above the ridge, I = 512-2048 and inf
  python3 ridge.py curve     the opt curve: ridge_arms (I <= 512) + ridge_high (I > 512, inf)"""
import collections, glob, json, os, re, sys
import numpy as np
from lmdata import ROOT

DIRS = os.environ.get('LM_DATA', os.path.join(ROOT, 'data')).split(':')


def job(kind): return os.environ.get(f'JOB_{kind.upper()}', '*')

SPEC_FLOP_CYC = 8192   # bf16 FLOP per cycle per SM (M128 N256 K16 MMA in 128 cycles)


def files(d, kind, jb):
    """Row files <kind>_<job>_r<rank>.jsonl in d. jb = job id or '*' (any job id; a job id has no '_', so set ridge_fp8 does
    not match the files of set ridge_fp8_roof)."""
    pat = re.compile(re.escape(kind) + '_' + ('[^_]+' if jb == '*' else re.escape(jb)) + r'_r\d+\.jsonl$')
    return [f for f in sorted(glob.glob(f'{d}/{kind}_*_r*.jsonl')) if pat.match(os.path.basename(f))]


def load(kinds, dirs=None, jb=None):
    """Rows by key (board, arm, I, data, noload, set tag, n). Tag = set name if several sets are loaded, else ''.
    dirs: default DIRS. jb: job id; default job(kind); '*' = all jobs."""
    g = collections.defaultdict(list); hangs = []
    for kind in kinds:
        for d in dirs or DIRS:
            for f in files(d, kind, jb or job(kind)):
                for l in open(f):
                    r = json.loads(l)
                    if r.get('hang'): hangs.append(r['cfg']); continue
                    tag = r['name'] if len(kinds) > 1 else ''
                    g[(r['bus'][5:7], r.get('xarm', 'base'), r['I'], r['data'], r.get('noload', 0), tag, r['n'])].append(r)
    return g, hangs


def med(rows, f): return float(np.median([r[f] for r in rows]))


def agg(vals):
    v = [x for x in vals if x == x]
    if not v: return '-'
    return f'{np.median(v):.1f} [{min(v):.1f}, {max(v):.1f}]' if len(v) > 1 else f'{v[0]:.1f}'

ARMS = ('naive', 'K', 'L', 'C2', 'KL', 'KC2', 'LC2', 'opt')


def anchors(g):
    anc = {}
    for b in sorted({k[0] for k in g}):
        for n in sorted({k[6] for k in g}):
            z0 = [r for k, v in g.items() if k[0] == b and k[2] == '0' and k[3] == 'zero' and k[6] == n for r in v]
            zi = [r for k, v in g.items() if k[0] == b and k[2] == 'inf' and k[3] == 'zero' and k[6] == n for r in v]
            if z0 and zi: anc[(b, n)] = (med(z0, 'A_main'), med(zi, 'A_main'))
    return anc


def get(g, b, a, I, d, n, nl=0):   # rows of one key, any set tag
    return next((v for k, v in g.items() if k[:5] == (b, a, I, d, nl) and k[6] == n), None)


def table(title, rows, Is):
    print(f'## {title}: median [min, max] over boards\n')
    print('| arm | ' + ' | '.join(f'I={I}' for I in Is) + ' |'); print('|---' * (len(Is) + 1) + '|')
    for lab, cells in rows: print(f'| {lab} | ' + ' | '.join(cells) + ' |')
    print()


def smoke():
    g, hangs = load(['ridge_smoke'])
    boards = sorted({k[0] for k in g})
    print(f'# ridge smoke: set ridge_smoke, boards {", ".join(boards)}\n')
    if hangs: print('HANG rows:', *hangs, sep='\n  '); print()
    anc = anchors(g)
    print('## Anchors (zero data, naive): BW TB/s (I = 0), P TFLOP/s (I = inf)\n')
    print('| board | n | BW | P |'); print('|---|---|---|---|')
    for (b, n), (bw, P) in sorted(anc.items()): print(f'| {b} | {n} | {bw:.3f} | {P:.0f} |')
    print()
    Is = ['128', '256', '320', '512']
    for d in ('zero', 'urand'):
        rows = []
        for lab, fn in (('naive TFLOP/s', lambda b, I: med(get(g, b, 'naive', I, d, 148), 'A_main')),
                        ('opt TFLOP/s', lambda b, I: med(get(g, b, 'opt', I, d, 148), 'A_main')),
                        ('opt / naive - 1, %', lambda b, I: 100 * (med(get(g, b, 'opt', I, d, 148), 'A_main') / med(get(g, b, 'naive', I, d, 148), 'A_main') - 1)),
                        ('naive MHz', lambda b, I: med(get(g, b, 'naive', I, d, 148), 'mhz_true')),
                        ('opt MHz', lambda b, I: med(get(g, b, 'opt', I, d, 148), 'mhz_true'))):
            rows.append((lab, [agg([fn(b, I) for b in boards if get(g, b, 'naive', I, d, 148) and get(g, b, 'opt', I, d, 148)]) for I in Is]))
        table(f'{d} data, n = 148', rows, Is)
    rows = []
    for a in ('naive', 'opt'):
        nl = [128 * 4 * anc[(b, 148)][1] / med(get(g, b, a, '256', 'zero', 148, 1), 'A_main') for b in boards if get(g, b, a, '256', 'zero', 148, 1) and (b, 148) in anc]
        hi = [med(get(g, b, a, '768', 'zero', 148), 'A_main') for b in boards if get(g, b, a, '768', 'zero', 148)]
        rows.append((a, [agg(nl), agg(hi)]))
    print('## Checks: noload cycles per tile at I = 256 (k = 4); TFLOP/s at I = 768 (must be <= P)\n')
    print('| arm | noload cycles, I = 256 | TFLOP/s, I = 768 |'); print('|---|---|---|')
    for lab, c in rows: print(f'| {lab} | {c[0]} | {c[1]} |')
    print()


def arms():
    g, hangs = load(['ridge_arms', 'ridge_loop'])
    boards = sorted({k[0] for k in g})
    print(f'# ridge arms: sets ridge_arms + ridge_loop, boards {", ".join(boards)}\n')
    if hangs: print('HANG rows:', *hangs, sep='\n  '); print()
    anc = anchors(g)
    print('## Anchors (zero data, naive): BW TB/s (I = 0), P TFLOP/s (I = inf)\n')
    print('| board | n | BW | P | ridge |'); print('|---|---|---|---|---|')
    for (b, n), (bw, P) in sorted(anc.items()): print(f'| {b} | {n} | {bw:.3f} | {P:.0f} | {P / bw:.0f} |')
    print()

    def grid(n, arms, Is, fn):
        rows = []
        for a in arms:
            cells = []
            for I in Is:
                vals = []
                for b in boards:
                    if (b, n) not in anc: continue
                    x = fn(b, a, I, n, *anc[(b, n)])
                    if x is not None: vals.append(x)
                cells.append(agg(vals))
            rows.append((a, cells))
        return rows

    def rate(d): return lambda b, a, I, n, bw, P: (lambda r: med(r, 'A_main') if r else None)(get(g, b, a, I, d, n))
    def vs(d, ref): return lambda b, a, I, n, bw, P: (lambda r, q: 100 * (med(r, 'A_main') / med(q, 'A_main') - 1) if r and q else None)(get(g, b, a, I, d, n), get(g, b, ref, I, d, n))
    def share(d): return lambda b, a, I, n, bw, P: (lambda r: 100 * med(r, 'A_main') / min(int(I) * bw, P) if r else None)(get(g, b, a, I, d, n))
    def rowclk(d): return lambda b, a, I, n, bw, P: (lambda r: 100 * med(r, 'A_main') / min(int(I) * bw, n * 8192 * med(r, 'mhz_true') * 1e-6) if r else None)(get(g, b, a, I, d, n))
    def cyc(d): return lambda b, a, I, n, bw, P: (lambda r: n * 16384 * med(r, 'mhz_true') * 1e6 * int(I) / (med(r, 'A_main') * 1e12) if r else None)(get(g, b, a, I, d, n))
    def fld(d, f): return lambda b, a, I, n, bw, P: (lambda r: med(r, f) if r else None)(get(g, b, a, I, d, n))
    def caploss(b, a, I, n, bw, P):
        z, u = get(g, b, a, I, 'zero', n), get(g, b, a, I, 'urand', n)
        return 100 * (1 - med(u, 'A_main') / med(z, 'A_main')) if z and u else None

    for n, arms in ((148, ARMS), (96, ('naive', 'opt'))):
        Is = sorted({k[2] for k in g if k[6] == n and k[4] == 0 and k[2] not in ('0', 'inf')}, key=int)
        if not Is: continue
        print(f'# n = {n} SMs\n')
        for title, fn in [('TFLOP/s, zero data', rate('zero')), ('TFLOP/s, urand', rate('urand')),
                          ('Rate vs naive, zero data, %', vs('zero', 'naive')), ('Rate vs naive, urand, %', vs('urand', 'naive')),
                          ('Rate vs opt, urand, % (leave-one-out: KL = opt - C2, KC2 = opt - L, LC2 = opt - K)', vs('urand', 'opt')),
                          ('Cap loss % = 1 - urand / zero', caploss),
                          ('Share of the uncapped roofline min(I BW, P), zero data, %', share('zero')),
                          ('Share of the uncapped roofline min(I BW, P), urand, %', share('urand')),
                          ('Share of the roofline at the row clock min(I BW, n 8192 f), urand, %', rowclk('urand')),
                          ('SM cycles per 16 KB tile, zero data', cyc('zero')), ('SM cycles per 16 KB tile, urand', cyc('urand')),
                          ('Probe clock MHz, zero data', fld('zero', 'mhz_true')), ('Probe clock MHz, urand', fld('urand', 'mhz_true')),
                          ('Power W, zero data', fld('zero', 'P_W')), ('Power W, urand', fld('urand', 'P_W')),
                          ('share4, zero data', fld('zero', 'share4')), ('share4, urand', fld('urand', 'share4'))]:
            rows = grid(n, arms, Is, fn)
            if all(c == '-' for _, cs in rows for c in cs): continue
            table(f'{title} (n = {n})', rows, Is)

    # loop alone: cycles per tile at k = 1..8 MMAs per tile, and a least-squares line L + c k over the k where the loop
    # sets the rate. At the other k the rate is the tensor time 128 k, which says nothing about the loop cost.
    nI = sorted({k[2] for k in g if k[4] == 1}, key=int)
    if nI:
        print('## Loop alone (noload, zero data, n = 148): cycles per tile = 128 k P / A; fit L + c k (least squares over '
              'the k with cycles > 1.02 x 128 k, the loop-bound k; - = fewer than 2 such k)\n')
        print('| arm | ' + ' | '.join(f'k={int(I) // 64}' for I in nI) + ' | L | c | fit k |'); print('|---' * (len(nI) + 4) + '|')
        for a in ARMS:
            cells, fits = [], []
            for I in nI:
                vals = [128 * (int(I) // 64) * anc[(b, 148)][1] / med(get(g, b, a, I, 'zero', 148, 1), 'A_main')
                        for b in boards if get(g, b, a, I, 'zero', 148, 1) and (b, 148) in anc]
                cells.append(agg(vals))
            used = set()
            for b in boards:
                ks, ys = [], []
                for I in nI:
                    r = get(g, b, a, I, 'zero', 148, 1)
                    if not (r and (b, 148) in anc): continue
                    k = int(I) // 64; y = 128 * k * anc[(b, 148)][1] / med(r, 'A_main')
                    if y > 1.02 * 128 * k: ks.append(k); ys.append(y)
                if len(ks) >= 2: fits.append(np.polyfit(ks, ys, 1)); used.add(f'{min(ks)}-{max(ks)}' if len(ks) == max(ks) - min(ks) + 1 else ','.join(map(str, ks)))
            L = agg([f[1] for f in fits]); c = agg([f[0] for f in fits])
            print(f'| {a} | ' + ' | '.join(cells) + f' | {L} | {c} | {" / ".join(sorted(used)) or "-"} |')
        print()


FIELDS = ('A_main', 'mhz_true', 'P_W', 'share4')


def curve(dirs=None, jb=None):
    """The opt curve at n = 148: ridge_arms for I = 128-512 (arm opt), ridge_high for I = 640-2048 (arm opt) and I = inf (arm naive: at
    I = inf there is no TMA stream). Each set uses its own anchors (zero data, naive, same board).
    RIDGE_SET=one: all I from set ridge_one (files ridge_one_a, ridge_one_b; one job, harness/configs.py).
    Returns {(I, data): {field: [per-board median over rounds]}} with extra fields R (= min(I BW, P)), share (% of R),
    rowclk (% of min(I BW, 148 x 8192 x f)); and {'BW': [...], 'P': [...]} (ridge_arms anchors, per board).
    dirs, jb: as in load()."""
    out = collections.defaultdict(lambda: collections.defaultdict(list)); anc_out = {'BW': [], 'P': []}
    src = ((('ridge_arms',), ('128', '192', '256', '320', '384', '512')), (('ridge_high',), ('640', '768', '1024', '1536', '2048', 'inf')))
    if os.environ.get('RIDGE_SET') == 'one':   # set ridge_one (one job for all I): files ridge_one_a and ridge_one_b
        src = ((('ridge_one_a', 'ridge_one_b'), ('128', '192', '256', '320', '384', '512', '640', '768', '1024', '1536', '2048', 'inf')),)
    for kinds, Is in src:
        g, _ = load(list(kinds), dirs, jb); anc = anchors(g)
        for b in sorted({k[0] for k in g}):
            if (b, 148) not in anc: continue
            bw, P = anc[(b, 148)]
            if kinds[0] != 'ridge_high': anc_out['BW'].append(bw); anc_out['P'].append(P)
            for I in Is:
                for d in ('urand', 'zero'):
                    r = get(g, b, 'naive' if I == 'inf' else 'opt', I, d, 148)
                    if not r: continue
                    o = out[(I, d)]
                    for f in FIELDS: o[f].append(med(r, f))
                    A, f = med(r, 'A_main'), med(r, 'mhz_true')
                    R = P if I == 'inf' else min(int(I) * bw, P)
                    peak = 148 * SPEC_FLOP_CYC * f * 1e-6
                    o['R'].append(R); o['share'].append(100 * A / R)
                    o['rowclk'].append(100 * A / (peak if I == 'inf' else min(int(I) * bw, peak)))
    return out, anc_out


def curve_table():
    c, anc = curve()
    Is = [I for I in ('128', '192', '256', '320', '384', '512', '640', '768', '1024', '1536', '2048', 'inf') if (I, 'urand') in c]
    one = os.environ.get('RIDGE_SET') == 'one'
    print('# Ridge curve: opt, n = 148 ' + ('(set ridge_one: all I, one job)\n' if one else '(ridge_arms: I = 128-512, ridge_high: I = 640-2048, inf)\n'))
    print(f'Anchors ({"ridge_one" if one else "ridge_arms"}, zero data): BW {agg(anc["BW"])} TB/s, P {agg(anc["P"])} TFLOP/s, ridge P / BW = '
          f'{np.median(anc["P"]) / np.median(anc["BW"]):.0f}\n')
    rows = [(f'{lab}, {d}', [agg(c[(I, d)][f]) for I in Is]) for d in ('urand', 'zero')
            for lab, f in (('TFLOP/s', 'A_main'), ('% of R = min(I BW, P)', 'share'), ('% of the roofline at the row clock', 'rowclk'),
                           ('SM clock MHz', 'mhz_true'), ('power W', 'P_W'), ('share4', 'share4'))]
    table('opt curve', rows, Is)


def high():
    g, hangs = load(['ridge_high'])
    boards = sorted({k[0] for k in g})
    print(f'# Above the ridge: set ridge_high, boards {", ".join(boards)}\n')
    if hangs: print('HANG rows:', *hangs, sep='\n  '); print()
    anc = anchors(g)
    print('## Anchors (zero data, naive): BW TB/s (I = 0), P TFLOP/s (I = inf)\n')
    print('| board | BW | P |'); print('|---|---|---|')
    for (b, n), (bw, P) in sorted(anc.items()): print(f'| {b} | {bw:.3f} | {P:.0f} |')
    print()
    Is = ['512', '640', '768', '1024', '1536', '2048', 'inf']
    def cell(d, fn):
        out = []
        for I in Is:
            vals = []
            for b in boards:
                r = get(g, b, 'naive' if I == 'inf' else 'opt', I, d, 148)
                if r and (b, 148) in anc: vals.append(fn(r, *anc[(b, 148)]))
            out.append(agg(vals))
        return out
    peak = lambda r: 148 * SPEC_FLOP_CYC * med(r, 'mhz_true') * 1e-6
    rows = [('TFLOP/s, urand', cell('urand', lambda r, bw, P: med(r, 'A_main'))),
            ('% of P, urand', cell('urand', lambda r, bw, P: 100 * med(r, 'A_main') / P)),
            ('SM clock MHz, urand', cell('urand', lambda r, bw, P: med(r, 'mhz_true'))),
            ('% of the tensor peak at the row clock, urand', cell('urand', lambda r, bw, P: 100 * med(r, 'A_main') / peak(r))),
            ('power W, urand', cell('urand', lambda r, bw, P: med(r, 'P_W'))),
            ('share4, urand', cell('urand', lambda r, bw, P: med(r, 'share4'))),
            ('TFLOP/s, zero', cell('zero', lambda r, bw, P: med(r, 'A_main'))),
            ('SM clock MHz, zero', cell('zero', lambda r, bw, P: med(r, 'mhz_true'))),
            ('power W, zero', cell('zero', lambda r, bw, P: med(r, 'P_W'))),
            ('share4, zero', cell('zero', lambda r, bw, P: med(r, 'share4')))]
    table('opt above the ridge (I = inf: arm naive, no HBM loads), n = 148', rows, Is)


# ---------------------------------------------------------------- fp8 (kernel/ridge/ridge.cu dtype=fp8; results/ridge_fp8.md)
# Sets ridge_fp8_smoke, ridge_fp8_roof, ridge_fp8. One MMA = 128 FLOP per tile byte, 16384 FLOP per cycle per SM.
# Roofline R = min(I BW, P) with BW (zero, I = 0) and P (zero, I = inf) of the same board, n = 148, set ridge_fp8.
# Usage: python3 ridge.py ab [<job>]  (bf16 A/B, set ridge_smoke: rows of the new binary in $LM_DATA, rows of the reference
#        binary in $LM_DATA/ab_ref; default: all job ids)
#        python3 ridge.py fp8smoke | fp8roof | fp8
FP8_CYC = 16384


def ab(jb=None):
    jb = jb or (sys.argv[2] if len(sys.argv) > 2 else '*'); base = DIRS[0]
    def rows(d):
        o = collections.defaultdict(list)
        for f in files(d, 'ridge_smoke', jb):
            for l in open(f):
                r = json.loads(l)
                if not r.get('hang'): o[(r['bus'][5:7], r['xarm'], r['I'], r['data'], r.get('noload', 0))].append(r)
        return o
    ref, new = rows(os.path.join(base, 'ab_ref')), rows(base)
    print(f'# bf16 A/B, set ridge_smoke, job {jb}: new binary / reference binary (build/ridge_bf16_ref)\n')
    print('Per row key (board, arm, I, data): median over the 2 rounds. "within" = |round 1 / round 2 - 1| inside one binary.\n')
    print('| arm | data | I | new / ref - 1, % (per board) | ref within, % | new within, % | MHz ref | MHz new |'); print('|---|---|---|---|---|---|---|---|')
    allr = collections.defaultdict(list); keys = sorted({k[1:] for k in ref if k in new}, key=lambda k: (k[0], k[2], int(k[1]) if k[1] != 'inf' else 9999))
    for arm, I, d, nl in keys:
        dl, wr, wn, fr, fn = [], [], [], [], []
        for b in sorted({k[0] for k in ref}):
            k = (b, arm, I, d, nl)
            if k not in ref or k not in new: continue
            ra, na = [r['A_main'] for r in ref[k]], [r['A_main'] for r in new[k]]
            dl.append(100 * (np.median(na) / np.median(ra) - 1)); allr[(arm, nl)].append(dl[-1])
            if len(ra) > 1: wr.append(100 * abs(ra[0] / ra[1] - 1))
            if len(na) > 1: wn.append(100 * abs(na[0] / na[1] - 1))
            fr.append(np.median([r['mhz_true'] for r in ref[k]])); fn.append(np.median([r['mhz_true'] for r in new[k]]))
        lab = arm + (' noload' if nl else '')
        print(f'| {lab} | {d} | {I} | ' + ', '.join(f'{x:+.2f}' for x in dl) + f' | {agg(wr)} | {agg(wn)} | {agg(fr)} | {agg(fn)} |')
    print()
    for (arm, nl), v in sorted(allr.items()):
        print(f'{arm}{" noload" if nl else ""}: new / ref - 1 over all rows and boards: median {np.median(v):+.2f} %, min {min(v):+.2f} %, max {max(v):+.2f} % (n = {len(v)})')


def _g8(g, tag, b, a, I, d, n, nl=0):
    return next((v for k, v in g.items() if k[:5] == (b, a, I, d, nl) and k[5] == tag and k[6] == n), None)


def fp8smoke():
    g, hangs = load(['ridge_fp8_smoke']); T = ''
    boards = sorted({k[0] for k in g})
    print(f'# fp8 smoke: set ridge_fp8_smoke, boards {", ".join(boards)}\n')
    if hangs: print('HANG rows:', *hangs, sep='\n  ')
    print('| arm | I | data | noload | TFLOP/s | TB/s | MHz | W | share4 | valid_zero |'); print('|---|---|---|---|---|---|---|---|---|---|')
    for k in sorted(g, key=lambda k: (k[0], k[4], k[1], k[3], k[2] if k[2] in ('0', 'inf') else '%05d' % int(k[2]))):
        v = g[k]; print(f'| {k[0]} {k[1]} | {k[2]} | {k[3]} | {k[4]} | {med(v, "A_main"):.1f} | {med(v, "TBs"):.3f} | {med(v, "mhz_true"):.0f} | {med(v, "P_W"):.0f} | {med(v, "share4"):.2f} | {int(min(r["valid_zero"] for r in v))} |')
    print()


def fp8roof():
    g, hangs = load(['ridge_fp8_roof']); boards = sorted({k[0] for k in g})
    print(f'# fp8 roofline: set ridge_fp8_roof (zero data), boards {", ".join(boards)}\n')
    if hangs: print('HANG rows:', *hangs, sep='\n  ')
    anc = anchors(g)
    print('## Anchors: BW TB/s (I = 0), P TFLOP/s (I = inf), per board and n; clock and share4 of the I = inf row\n')
    print('| board | n | BW | P | P / n x 148 | ridge P / BW | MHz (inf) | share4 (inf) | P / (n x 16384 x f) |'); print('|---|---|---|---|---|---|---|---|---|')
    for (b, n), (bw, P) in sorted(anc.items()):
        r = get(g, b, 'naive', 'inf', 'zero', n)
        print(f'| {b} | {n} | {bw:.3f} | {P:.0f} | {P / n * 148:.0f} | {P / bw:.0f} | {med(r, "mhz_true"):.0f} | {med(r, "share4"):.2f} | {100 * P * 1e6 / (n * FP8_CYC * med(r, "mhz_true")):.1f} % |')
    print()
    Is = sorted({k[2] for k in g if k[1] == 'opt'}, key=int)
    for n in (96, 148):
        def cell(fn):
            return [agg([fn(get(g, b, 'opt', I, 'zero', n), *anc[(b, n)], int(I)) for b in boards if get(g, b, 'opt', I, 'zero', n) and (b, n) in anc]) for I in Is]
        rows = [('TFLOP/s', cell(lambda r, bw, P, I: med(r, 'A_main'))),
                ('% of min(I BW, P)', cell(lambda r, bw, P, I: 100 * med(r, 'A_main') / min(I * bw, P))),
                ('% of the roofline at the row clock', cell(lambda r, bw, P, I: 100 * med(r, 'A_main') / min(I * bw, n * FP8_CYC * med(r, 'mhz_true') * 1e-6))),
                ('SM clock MHz', cell(lambda r, bw, P, I: med(r, 'mhz_true'))), ('power W', cell(lambda r, bw, P, I: med(r, 'P_W'))),
                ('share4', cell(lambda r, bw, P, I: med(r, 'share4')))]
        table(f'opt, zero data, n = {n}', rows, Is)


def fp8curve(set_main='ridge_fp8'):
    """{(n, data, I): {field: [per-board median]}} for opt (arm naive at I = 0 / inf) with R, share, rowclk; anchors per (n) from the same set(s)."""
    g, _ = load([set_main, 'ridge_fp8_roof']); out = collections.defaultdict(lambda: collections.defaultdict(list)); A = {'BW': [], 'P': []}
    ancs = anchors(g)
    for b in sorted({k[0] for k in g}):
        for n in (148, 96):
            if (b, n) in ancs: bw, P = ancs[(b, n)]
            elif n == 96 and any(k[1] == 96 for k in ancs): bw, P = (float(np.median([v[i] for k, v in ancs.items() if k[1] == 96])) for i in (0, 1))   # n = 96 anchors only on the roof-set boards: pooled
            else: continue
            if n == 148 and (b, n) in ancs: A['BW'].append(bw); A['P'].append(P)
            for I in sorted({k[2] for k in g}, key=lambda x: 9999 if x == 'inf' else int(x)):
                for d in ('urand', 'urandx', 'zero'):
                    r = _g8(g, set_main, b, 'naive' if I in ('0', 'inf') else 'opt', I, d, n)
                    if not r: continue
                    o = out[(n, d, I)]
                    for f in FIELDS + ('w_max_nvml',): o[f].append(med(r, f))
                    a, f = med(r, 'A_main'), med(r, 'mhz_true'); peak = n * FP8_CYC * f * 1e-6
                    R = P if I == 'inf' else (bw if I == '0' else min(int(I) * bw, P)); Rc = peak if I == 'inf' else (bw if I == '0' else min(int(I) * bw, peak))
                    o['R'].append(R); o['share'].append(100 * a / R); o['rowclk'].append(100 * a / Rc)
                    z = _g8(g, set_main, b, 'naive' if I in ('0', 'inf') else 'opt', I, 'zero', n)
                    if z and d != 'zero': o['caploss'].append(100 * (1 - a / med(z, 'A_main')))
    return out, A


def fp8():
    c, A = fp8curve()
    Is = sorted({k[2] for k in c if k[0] == 148 and k[1] == 'urand'}, key=lambda x: 9999 if x == 'inf' else int(x))
    print('# fp8 ridge curve: opt, n = 148 (set ridge_fp8; anchors I = 0 and inf, zero data, same board)\n')
    print(f'Anchors (zero data): BW {agg(A["BW"])} TB/s, P {agg(A["P"])} TFLOP/s, ridge P / BW = {np.median(A["P"]) / np.median(A["BW"]):.0f}\n')
    def row(n, d, lab, f, Is_):
        return (f'{lab}, {d}', [agg(c[(n, d, I)][f]) if (n, d, I) in c else '-' for I in Is_])
    for d in ('urand', 'zero', 'urandx'):
        Id = [I for I in Is if (148, d, I) in c]
        if not Id: continue
        table(f'n = 148, {d} data', [row(148, d, lab, f, Id) for lab, f in (('TFLOP/s', 'A_main'), ('% of R = min(I BW, P)', 'share'), ('% of the roofline at the row clock', 'rowclk'),
                                       ('SM clock MHz', 'mhz_true'), ('power W (P_W)', 'P_W'), ('1 s NVML power W', 'w_max_nvml'), ('share4', 'share4')) + ((('cap loss vs zero, %', 'caploss'),) if d != 'zero' else ())], Id)
    I96 = sorted({k[2] for k in c if k[0] == 96 and k[1] == 'urand'}, key=int)
    if I96: table('n = 96, urand (R uses the n = 96 anchors of set ridge_fp8_roof)', [row(96, 'urand', lab, f, I96) for lab, f in (('TFLOP/s', 'A_main'), ('% of R', 'share'), ('% of the roofline at the row clock', 'rowclk'), ('SM clock MHz', 'mhz_true'), ('power W (P_W)', 'P_W'), ('1 s NVML power W', 'w_max_nvml'), ('share4', 'share4'))], I96)


if __name__ == '__main__':
    {'smoke': smoke, 'arms': arms, 'high': high, 'curve': curve_table, 'ab': ab, 'fp8smoke': fp8smoke,
     'fp8roof': fp8roof, 'fp8': fp8}[sys.argv[1] if len(sys.argv) > 1 else 'arms']()
