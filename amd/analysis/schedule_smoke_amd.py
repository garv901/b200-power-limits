"""Smoke check and calibration of build/amd/schedule (set amd_qs): health of every row, MFMA speed, light work rates
(quota and pool mode), rate vs CU count, and one row of each split shape. Prints the ~100 ms quotas (Q100) for configs_amd.py.
Run: cd analysis && LM_DATA=../data JOB_AMD_QS=<job>[,<job>] python ../amd/analysis/schedule_smoke_amd.py"""
import os, sys, json, glob, collections
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'harness'))
from configs_amd import Q100, HQ, N  # noqa: E402

KIND = {0: 'G', 1: 'Hq', 2: 'Cq', 3: 'Hp', 4: 'Cp', 5: 'Fq', 6: 'Fp', 7: 'Pq', 8: 'Pp', 9: 'Yq', 10: 'Zq', 11: 'Yp', 12: 'Zp', 13: 'Xq', 14: 'Xp'}
UNIT = {'C': 'MB', 'Y': 'MB', 'Z': 'MB', 'X': 'MB', 'F': 'units', 'P': 'hops'}


def load(jobs):
    R = []
    for j in jobs.split(','):
        for f in sorted(glob.glob(os.path.join(os.environ.get('LM_DATA', '../data'), f'amd_qs_{j}_r*.jsonl'))):
            R += [json.loads(l) for l in open(f) if l.strip()]
    return R


def work_units(r, g, ph):   # work of one phase in its config unit (wave batches, MB, units, hops)
    k = KIND[r[('g1_' if g else '') + 'ph_kind'][ph]]; w = r[('g1_' if g else '') + 'ph_work'][ph]
    if k[0] == 'C': return w * 32768 / 2**20 if k == 'Cp' else w / 2**20
    if k[0] in 'YZX': return w * 8192 / 2**20 if k.endswith('p') else w / 2**20
    return w


def main():
    R = load(os.environ.get('JOB_AMD_QS', ''))
    if not R: sys.exit('no rows: set JOB_AMD_QS')
    bad = [r for r in R if not r['reset_ok'] or r['placement_errors'] or r['unfinished']]
    print(f'{len(R)} rows, GPUs {sorted({r["gpu_id"] for r in R})}; rows with reset 0x4 / placement errors / unfinished phases: {len(bad)}')
    for r in bad: print('  bad:', r['arm'], r['data'], r['reset_ok'], r['placement_errors'], r['unfinished'])
    short = [r for r in R if any(e < l for e, l in zip(r['pool_end'], r['pool_lim']) if l)]
    print(f'rows with a pool left non-empty: {len(short)}')
    by = collections.defaultdict(list)
    for r in R: by[(r['arm'], r['data'], r['hr'])].append(r)
    med = lambda X, f: float(np.median([f(r) for r in X]))
    print('\n| arm | data | hr | rows | total ms | MFMA TFLOP/s | clock MHz (group 0, phase 0) | board W | energy J |')
    print('|---|---|---|---|---|---|---|---|---|')
    for (a, d, h), X in sorted(by.items()):
        if not a.startswith('H') or '-' in a: continue
        tf = med(X, lambda r: r['ph_work'][0] * r['fl_b'] / (r['ph_end_max_ms'][0] * 1e-3) * 1e-12)
        print(f'| {a} | {d} | {h} | {len(X)} | {med(X, lambda r: r["total_ms"]):.1f} | {tf:.0f} | {med(X, lambda r: r["ph_clk_med"][0]):.0f} | {med(X, lambda r: r["P_W_counter"]):.0f} | {med(X, lambda r: r["energy_J"]):.0f} |')
    print('\n## Light work alone (urand, hr=none): rate and the quota for ~100 ms per CU\n')
    print('| X | mode | rows | total ms | work per CU | rate per CU per ms | clock MHz | -> X100 |')
    print('|---|---|---|---|---|---|---|---|')
    q100 = {}
    for x in Q100:
        for mode in ('1', 'p'):
            X = by.get((f'{x}{mode}', 'urand', 'none'), [])
            if not X: continue
            ms = med(X, lambda r: r['total_ms']); wcu = med(X, lambda r: work_units(r, 0, 0)) / N
            rate = wcu / ms; q100.setdefault(x, rate * 100)
            print(f'| {x} | {"quota" if mode == "1" else "pool"} | {len(X)} | {ms:.1f} | {wcu:.0f} {UNIT[x]} | {rate:.2f} | {med(X, lambda r: r["ph_clk_med"][0]):.0f} | {rate * 100:.0f} |')
    print('\nQ100 from the quota rows:', {k: round(v) for k, v in q100.items()})
    print('\n## Pool rate vs CU count (the other CUs idle): work per ms of the whole GPU, relative to 304 CUs\n')
    print('| X | CUs | ms | rate / rate at 304 | clock MHz |')
    print('|---|---|---|---|---|')
    for x in 'HFYZ':
        full = by.get((f'{x}p' if x != 'H' else 'H1', 'urand', 'none'), [])
        for n in (152, 248, 304):
            X = full if n == 304 else by.get((f'{x}n{n}', 'urand', 'none'), [])
            if not X: continue
            rt = med(X, lambda r: work_units(r, 0, 0) / r['ph_end_max_ms'][0])
            ref = med(full, lambda r: work_units(r, 0, 0) / r['ph_end_max_ms'][0]) if full else np.nan
            print(f'| {x} | {n} | {med(X, lambda r: r["ph_end_max_ms"][0]):.1f} | {rt / ref:.3f} | {med(X, lambda r: r["ph_clk_med"][0]):.0f} |')
    print('\n## Split shapes (pooled MFMA ~100 ms of 304 CUs + light pool): total time, per group: phase ends, clock and share of the MFMA pool\n')
    print('| arm | data | rows | total ms | energy J | g0 CUs | g0 ends ms | g0 clock MHz | g1 ends ms | g1 clock MHz | MFMA share g0 |')
    print('|---|---|---|---|---|---|---|---|---|---|---|')
    for (a, d, h), X in sorted(by.items()):
        if '-' not in a: continue
        r0 = X[0]; two = 'g1_ph_kind' in r0
        hsh = med(X, lambda r: r['ph_work'][0] / (r['ph_work'][0] + (r['g1_ph_work'][1] if two else 0)))
        e0 = '/'.join(f'{med(X, lambda r, i=i: r["ph_end_max_ms"][i]):.0f}' for i in range(len(r0['ph_kind'])))
        c0 = '/'.join(f'{med(X, lambda r, i=i: r["ph_clk_med"][i]):.0f}' for i in range(len(r0['ph_kind'])))
        e1 = '/'.join(f'{med(X, lambda r, i=i: r["g1_ph_end_max_ms"][i]):.0f}' for i in range(len(r0['g1_ph_kind']))) if two else '-'
        c1 = '/'.join(f'{med(X, lambda r, i=i: r["g1_ph_clk_med"][i]):.0f}' for i in range(len(r0['g1_ph_kind']))) if two else '-'
        print(f'| {a} | {d} | {len(X)} | {med(X, lambda r: r["total_ms"]):.1f} | {med(X, lambda r: r["energy_J"]):.0f} | {r0["nh"]} | {e0} | {c0} | {e1} | {c1} | {hsh:.3f} |')


if __name__ == '__main__':
    main()
