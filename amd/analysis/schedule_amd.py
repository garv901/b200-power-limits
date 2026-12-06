"""Tables of the MI300X schedule sets (build/amd/schedule): amd_qk (CU split with a light co-runner) and amd_qc (order, time chunking).
Gain of an arm = time of the reference arm / time of the arm - 1 (positive = faster), per data kind, cells median [min, max] over all rounds of all jobs.
Per GPU = median over that GPU's rounds (GPUs sorted by id); claim = the per-GPU cap parts have the same sign and are all beyond 1 %.
Cap-attributable part = (1 + urand gain) / (1 + zero gain) - 1 (as results/schedule_*.md on B200).
Run: cd analysis && LM_DATA=../data JOB_AMD_QK=<job>[,<job>] JOB_AMD_QC=<job>[,...] python ../amd/analysis/schedule_amd.py [qk] [qc]"""
import os, sys, json, glob, collections
import numpy as np


def load(name, jobs):
    R = []
    for j in jobs.split(','):
        for f in sorted(glob.glob(os.path.join(os.environ.get('LM_DATA', '../data'), f'amd_{name}_{j}_r*.jsonl'))):
            R += [dict(json.loads(l), _src=os.path.basename(f)) for l in open(f) if l.strip()]
    return R


def cell(v, pct=False):
    v = np.asarray(v, float)
    if pct: return f'{np.median(v) * 100:+.1f} [{v.min() * 100:+.1f}, {v.max() * 100:+.1f}] %'
    return f'{np.median(v):.1f} [{v.min():.1f}, {v.max():.1f}]'


def health(R):
    bad = [r for r in R if not r['reset_ok'] or r['placement_errors'] or r['unfinished']]
    short = [r for r in R if any(e < l for e, l in zip(r['pool_end'], r['pool_lim']) if l)]
    print(f'{len(R)} rows, GPUs {sorted({r["gpu_id"] for r in R})}; bad rows (reset / placement / unfinished): {len(bad)}; pools left non-empty: {len(short)}')


def by_round(R):   # (arm, data) -> {(gpu, file, round): row}; one GPU can appear in several jobs
    T = collections.defaultdict(dict)
    for r in R: T[(r['arm'], r['data'])][(r['gpu_id'], r['_src'], r['round'])] = r
    return T


def gains(T, arm, ref, data):   # per (gpu, round) gain of arm against ref
    a, b = T.get((arm, data), {}), T.get((ref, data), {})
    return {k: b[k]['total_ms'] / a[k]['total_ms'] - 1 for k in a if k in b}


def table(T, rows):   # rows: [(label, arm, ref)]
    print('| arm | vs | urand ms | zero ms | urand gain | zero gain | cap-attributable | cap part per GPU (median) | claim | urand J | zero J |')
    print('|---|---|---|---|---|---|---|---|---|---|---|')
    for lab, arm, ref in rows:
        if (arm, 'urand') not in T: continue
        gu, gz = gains(T, arm, ref, 'urand'), gains(T, arm, ref, 'zero')
        cap = [(1 + gu[k]) / (1 + gz[k]) - 1 for k in gu if k in gz]
        pg = collections.defaultdict(list)
        for k in gu:
            if k in gz: pg[k[0]].append((1 + gu[k]) / (1 + gz[k]) - 1)
        pgm = [float(np.median(v)) for _, v in sorted(pg.items())]
        claim = ('yes' if (all(v > 0.01 for v in pgm) or all(v < -0.01 for v in pgm)) else 'no') if pgm and arm != ref else '-'
        pgs = ' / '.join(f'{v * 100:+.1f}' for v in pgm) + ' %' if pgm and arm != ref else '-'
        ms = lambda d: cell([r['total_ms'] for r in T[(arm, d)].values()])
        ej = lambda d: f'{np.median([r["energy_J"] for r in T[(arm, d)].values()]):.0f}'
        g = lambda x: cell(list(x.values()), True) if x and arm != ref else '-'
        print(f'| {lab} | {ref if arm != ref else "-"} | {ms("urand")} | {ms("zero")} | {g(gu)} | {g(gz)} | {cell(cap, True) if cap and arm != ref else "-"} | {pgs} | {claim} | {ej("urand")} | {ej("zero")} |')


def groups(T, arms):   # per group: phase ends and clocks, share of the MFMA pool done by group 0 (urand)
    print('\n| arm | data | g0 CUs | g0 phase ends ms | g0 clock MHz | g1 phase ends ms | g1 clock MHz | MFMA share g0 |')
    print('|---|---|---|---|---|---|---|---|')
    for a in arms:
        for d in ('urand', 'zero'):
            X = list(T.get((a, d), {}).values())
            if not X: continue
            r0 = X[0]; two = 'g1_ph_kind' in r0
            m = lambda f: float(np.median([f(r) for r in X]))
            e0 = '/'.join(f'{m(lambda r, i=i: r["ph_end_max_ms"][i]):.0f}' for i in range(len(r0['ph_kind'])))
            c0 = '/'.join(f'{m(lambda r, i=i: r["ph_clk_med"][i]):.0f}' for i in range(len(r0['ph_kind'])))
            e1 = '/'.join(f'{m(lambda r, i=i: r["g1_ph_end_max_ms"][i]):.0f}' for i in range(len(r0['g1_ph_kind']))) if two else '-'
            c1 = '/'.join(f'{m(lambda r, i=i: r["g1_ph_clk_med"][i]):.0f}' for i in range(len(r0['g1_ph_kind']))) if two else '-'
            sh = m(lambda r: r['ph_work'][0] / (r['ph_work'][0] + (r['g1_ph_work'][1] if two else 0)))
            print(f'| {a} | {d} | {r0["nh"]} | {e0} | {c0} | {e1} | {c1} | {sh:.3f} |')


def qk():
    R = load('qk', os.environ.get('JOB_AMD_QK', ''))
    if not R: return print('qk: no rows (set JOB_AMD_QK)')
    print('# amd_qk: CU split with a light co-runner (shared pools: ~600 ms MFMA + ~300 ms X on 304 CUs)\n'); health(R)
    T = by_round(R)
    for x in 'FPCYZX':
        print(f'\n## X = {x}\n')
        arms = [f'Ap-{x}', f'S152-{x}', f'S200-{x}', f'S248-{x}', f'H4-{x}']
        table(T, [(a, a, f'Ap-{x}') for a in arms])
        groups(T, arms)


def qc():
    R = load('qc', os.environ.get('JOB_AMD_QC', ''))
    if not R: return print('qc: no rows (set JOB_AMD_QC)')
    print('\n# amd_qc: order after a burst and time chunking\n'); health(R)
    T = by_round(R); print()
    table(T, [('O4-HCF', 'O4-HCF', 'O4-HFC'), ('O4-HYZ', 'O4-HYZ', 'O4-HZY'), ('B10-F', 'B10-F', 'A-F'), ('B10-Z', 'B10-Z', 'A-Z'),
              ('O4-HFC', 'O4-HFC', 'O4-HFC'), ('O4-HZY', 'O4-HZY', 'O4-HZY'), ('A-F', 'A-F', 'A-F'), ('A-Z', 'A-Z', 'A-Z')])


if __name__ == '__main__':
    which = sys.argv[1:] or ['qk', 'qc']
    if 'qk' in which: qk()
    if 'qc' in which: qc()
