"""MI300X results for phase 1 of the port (sets amd_p1, amd_l1, amd_l3, amd_gv), in the table style of analysis/.
Run: cd analysis && LM_DATA=../data python ../amd/analysis/amd_results.py [p1|l1|l3|gv ...] > ../results/amd/<name>.md
Jobs come from lmdata.JOBS (amd_* keys) or JOB_AMD_<SET>=<id>,<id>,...  Clock = clock64 / wall clock, all-CU median (MHz);
clock64 counts the shader clock (amd_smoke: ruler FMA per us / clock64 MHz = 0.1171 in every condition).
Per-GPU values are medians over events; cells are median [min, max] over GPUs (gpu = host:uuid)."""
import os, sys, collections
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'analysis'))
import lmdata  # noqa: E402
from lmdata import load, bygpu, wmed, heavy, burst_event, flag4, F, ratio, table, h2  # noqa: E402


def rows(kind):
    jobs = os.environ.get(f'JOB_{kind.upper()}', lmdata.JOBS.get(kind, ''))
    out = []
    for jb in filter(None, jobs.split(',')): out += load(kind, jb)
    if not out: sys.exit(f'no rows for {kind}: set JOB_{kind.upper()}=<job>[,<job>...]')
    return out


def gpus(R): return f'{len({r["gpu"] for r in R})} GPUs ({", ".join(sorted({r["host"] for r in R}))})'


def ppt_share(r, a, b):
    t = np.array(r['nv_t_ms']); s = np.array(r['nv_rsn']); m = (t >= a) & (t < b)
    return float(((s[m] & 4) > 0).mean()) if m.any() else np.nan


def p1():
    R = rows('amd_p1')
    h2(f'One burst of T ms after reset (set amd_p1, {gpus(R)}): clock and MFMA speed')
    by = collections.defaultdict(list)
    for r in R: by[(r['nA'], int(r['cfg']['T']), r['gap'], r['data'])].append(r)
    body = []
    for k in sorted(by):
        X = by[k]; ev = {id(r): burst_event(r) for r in X}
        g = lambda f: bygpu(X, lambda r: ev[id(r)][f])
        a = lambda r: r['ph_start_ms'][heavy(r)[0]]
        body.append([*k, F(g('first')), F(g('plat')), F(bygpu(X, lambda r: wmed(r, a(r) + 10, a(r) + 20))), F(g('late')), F(g('tf')),
                     F(bygpu(X, lambda r: ppt_share(r, a(r), ev[id(r)]['b'])), '%.2f'), F(g('f4off')), len(X)])
    table(['CUs', 'T ms', 'gap', 'data', 'first ms MHz', '2-10 ms', '10-20 ms', 'late MHz', 'TFLOP/s', 'PPT share in burst', 'last PPT ms after end', 'events'], body)
    print('\nPPT share = share of the 1 ms gpu_metrics samples in the burst whose PPT residency counter moved (the analogue of NVML 0x4).')
    print('late = the last 10 ms (or quarter) of the burst. first ms = 0-1 ms after the burst start.')
    h2('Clock after the burst (MHz, all-CU median; gap=dense: every CU runs the ruler FMA in the gap; sparse: 8 tracer CUs)')
    offs = [(0, 1), (1, 5), (5, 20), (20, 50), (50, 100), (100, 200), (200, 500), (500, 1000)]
    body = []
    for k in sorted(by):
        X = by[k]; end = lambda r: r['ph_end_ms'][heavy(r)[0]]
        body.append([*k, *[F(bygpu(X, lambda r, a=a, b=b: wmed(r, end(r) + a, end(r) + b))) for a, b in offs]])
    table(['CUs', 'T ms', 'gap', 'data', *[f'{a}-{b} ms' for a, b in offs]], body)


def l1():
    R = rows('amd_l1')
    h2(f'One 500 ms burst after reset vs CU count (set amd_l1, {gpus(R)})')
    by = collections.defaultdict(list)
    for r in R: by[(r['nA'], r['cfg'].get('xcds', 'all'), r['data'])].append(r)
    wins = [(0, 1), (2, 10), (20, 50), (100, 200), (420, 480)]
    body = []
    for k in sorted(by):
        X = by[k]; a = lambda r: r['ph_start_ms'][heavy(r)[0]]
        tf = bygpu(X, lambda r: burst_event(r)['tf'])
        body.append([*k, F(tf), F(bygpu(X, lambda r: burst_event(r)['tf'] / r['nA']), '%.2f'),
                     *[F(bygpu(X, lambda r, x=x, y=y: wmed(r, a(r) + x, a(r) + y))) for x, y in wins],
                     F(bygpu(X, lambda r: ppt_share(r, a(r), a(r) + 500)), '%.2f'), len(X)])
    table(['CUs', 'XCDs', 'data', 'TFLOP/s', 'TFLOP/s per CU', *[f'clock {x}-{y} ms' for x, y in wins], 'PPT share', 'events'], body)
    h2('Clock per XCD, 420-480 ms of the burst (urand; MHz, clock64 median over the CUs of each XCD)')
    body = []
    for k in sorted(by):
        if k[2] != 'urand': continue
        X = by[k]; a = lambda r: r['ph_start_ms'][heavy(r)[0]]
        body.append([k[0], k[1], *[F(bygpu(X, lambda r, d=d: wmed(r, a(r) + 420, a(r) + 480, d=d))) for d in range(8)]])
    table(['CUs', 'XCDs', *[f'XCD {d}' for d in range(8)]], body)
    print('\nWith xcds=0.1.2.3 the CUs of XCDs 4-7 do not run (no clock sample: n/a).')


def l3():
    R = rows('amd_l3')
    h2(f'Light work X for g ms right after A = 500 ms at 304 CUs (set amd_l3, {gpus(R)}); X rate / X rate after reset, and the clock in the gap')
    def gap(r):
        i = heavy(r)[-1] - 1; a, b = r['ph_start_ms'][i], r['ph_end_ms'][i]; k = r['ph_kind'][i]
        rate = r['ph_light'][i] / (b - a) if k in (2, 3) else (r['ph_batches'][i] * r['fl_b'] / (b - a) if k == 4 else np.nan)
        return rate, wmed(r, a, min(b, a + 10)), wmed(r, max(a, b - 10), b)
    def test_burst(r):
        i = heavy(r)[-1]; a, b = r['ph_start_ms'][i], r['ph_end_ms'][i]; return r['ph_batches'][i] / (b - a)
    tb_ref = bygpu([r for r in R if r['name'] == 'l3ref'], test_burst)
    body = []
    for x in ('copy', 'ffma', 'med152', 'idle'):
        ref = bygpu([r for r in R if r['name'] == 'l3x' and r['cfg']['X'] == x], lambda r: gap(r)[0])
        for g in (20, 50, 100, 200, 500):
            X = [r for r in R if r['name'] == 'l3' and r['cfg']['X'] == x and int(r['cfg']['g']) == g]
            body.append([x, g, F(bygpu(X, lambda r: gap(r)[0] / ref[r['gpu']] if r['gpu'] in ref else None), '%.3f') if x != 'idle' else '-',
                         F(bygpu(X, lambda r: gap(r)[1])), F(bygpu(X, lambda r: gap(r)[2])),
                         F(bygpu(X, lambda r: test_burst(r) / tb_ref[r['gpu']] if r['gpu'] in tb_ref else None), '%.3f'), len(X)])
    table(['X', 'g ms', 'X rate / after reset', 'gap clock, first 10 ms', 'gap clock, last 10 ms', '20 ms test burst / after reset', 'events'], body)
    print('\ncopy = HBM copy over 2 x 8 GB (nontemporal loads and stores). med152 = the MFMA loop on 152 CUs (19 per XCD).')


def gv():
    R = rows('amd_gv')
    h2(f'GEMV for 200 ms after a 100 ms burst at 304 CUs (set amd_gv, {gpus(R)})')
    print('W = 2 MB W (L2-resident in every XCD), X = 64 MB W (Infinity Cache), V = 8 GB W (HBM, one global row order), U = 8 GB W, CU-owned rows.\n')
    def win(r, j):   # j-th 10 ms GEMV window
        ks = [i for i, k in enumerate(r['ph_kind']) if k in (9, 10, 13, 15)]
        i = ks[j]; a, b = r['ph_start_ms'][i], r['ph_end_ms'][i]
        return r['ph_light'][i] / ((b - a) * 1e-3) * 1e-12, wmed(r, a, b)
    J = [(0, 1), (1, 2), (2, 5), (5, 10), (10, 20)]   # window index ranges = 0-10, 10-20, 20-50, 50-100, 100-200 ms
    def mean_win(r, a, b, q): return float(np.mean([win(r, j)[q] for j in range(a, b)]))
    body = []
    for x in ('W', 'X', 'V', 'U'):
        for B, d in (('0', 'urand'), ('100', 'urand'), ('100', 'zero')):
            X = [r for r in R if r['name'] == 'gv' and r['cfg']['X'] == x and r['cfg']['B'] == B and r['data'] == d]
            body.append([x, 'reset' if B == '0' else f'{d} burst', *[F(bygpu(X, lambda r, a=a, b=b: mean_win(r, a, b, 0)), '%.2f') for a, b in J],
                         *[F(bygpu(X, lambda r, a=a, b=b: mean_win(r, a, b, 1))) for a, b in J], len(X)])
    hdr = ['GEMV', 'after', *[f'TB/s {10*a}-{10*b} ms' for a, b in J], *[f'MHz {10*a}-{10*b} ms' for a, b in J], 'events']
    table(hdr, body)
    h2('GEMV rate after the burst / the same window after reset')
    body = []
    for x in ('W', 'X', 'V', 'U'):
        ref = bygpu([r for r in R if r['name'] == 'gv' and r['cfg']['X'] == x and r['cfg']['B'] == '0'], lambda r: mean_win(r, 0, 20, 0))
        for d in ('urand', 'zero'):
            X = [r for r in R if r['name'] == 'gv' and r['cfg']['X'] == x and r['cfg']['B'] == '100' and r['data'] == d]
            refw = {a: bygpu([r for r in R if r['name'] == 'gv' and r['cfg']['X'] == x and r['cfg']['B'] == '0'], lambda r, a=a, b=b: mean_win(r, a, b, 0)) for a, b in J}
            body.append([x, d, *[F(bygpu(X, lambda r, a=a, b=b: mean_win(r, a, b, 0) / refw[a][r['gpu']] if r['gpu'] in refw[a] else None), '%.3f') for a, b in J]])
    table(['GEMV', 'burst data', *[f'{10*a}-{10*b} ms' for a, b in J]], body)
    gi = [r for r in R if r['name'] == 'gvi']
    h2('Reference: clock in the idle gap after the 100 ms burst (gvi)')
    body = []
    for d in ('urand', 'zero'):
        X = [r for r in gi if r['data'] == d]; end = lambda r: r['ph_end_ms'][heavy(r)[0]]
        body.append([d, *[F(bygpu(X, lambda r, a=a, b=b: wmed(r, end(r) + a, end(r) + b))) for a, b in [(0, 10), (10, 20), (20, 50), (50, 100), (100, 200), (200, 400)]], len(X)])
    table(['burst data', '0-10 ms', '10-20', '20-50', '50-100', '100-200', '200-400', 'events'], body)


if __name__ == '__main__':
    for s in (sys.argv[1:] or ['p1', 'l1', 'l3', 'gv']): globals()[s]()
