"""Tables for the v4 runs.  python analyze.py DIR [DIR ...]   (each DIR = one harness --out, e.g. ep_M, tp_TPF)
R = pass time (real) / pass time (zero), median of passes (first pass dropped), max over ranks, mean over repeats.
Probe runs (name ends with _probe) are used only for clocks.
"""
import glob, json, os, sys
import numpy as np

STAGES = ('a_proj', 'a_idx', 'a_attn', 'a_o', 'a_ar', 'm_router', 'm_experts', 'm_ar')


def rows(d):
    return [json.loads(l) for l in open(os.path.join(d, 'runs.jsonl'))]


def pms(r):
    return max(m['pass_ms_med'] for m in r['ranks'])


summary = []
for d in sys.argv[1:]:
    R = rows(d)
    name = os.path.basename(d.rstrip('/'))
    tim = [r for r in R if not r['probe']]
    by = {}
    for r in tim:
        by.setdefault((r['regime'], r['data']), []).append(r)
    print(f'\n## {name}  ({tim[0]["mode"].upper()}, MoE {tim[0]["moe"]}, {tim[0]["layers"]} layers, {tim[0]["tokens_per_rank"]} tokens/rank)\n')
    print('| regime | data | runs | pass ms (max rank) | spread over ranks | R vs zero | power W (rank med) | energy J/pass (sum ranks) | power-limit share |')
    print('|---|---|---|---|---|---|---|---|---|')
    for (rg, dt), rr in sorted(by.items()):
        p = np.array([pms(r) for r in rr])
        z = np.mean([pms(r) for r in by.get((rg, 'zero'), rr)])
        spread = np.mean([max(m['pass_ms_med'] for m in r['ranks']) - min(m['pass_ms_med'] for m in r['ranks']) for r in rr])
        pw = np.median([m['power_w_med'] or np.nan for r in rr for m in r['ranks']])
        en = np.mean([sum((m['energy_j'] or np.nan) for m in r['ranks']) / r['passes'] for r in rr])
        lim = np.mean([np.mean([m['viol_ms'] for m in r['ranks']]) / (r['passes'] * pms(r)) for r in rr])
        print(f'| {rg} | {dt} | {len(rr)} | {p.mean():.1f} (±{p.std():.1f}) | {spread:.1f} | {p.mean() / z:.3f} | {pw:.0f} | {en:.0f} | {lim:.2f} |')
        if dt != 'zero':
            summary.append((name, rg, dt, z, p.mean(), p.mean() / z))
    # stage table (rank 0 and the slowest rank), stream
    for dt in ('zero', 'real'):
        rr = by.get(('stream', dt), [])
        if not rr:
            continue
        st0 = np.mean([[r['ranks'][0]['stage_ms'][s] for s in STAGES] for r in rr], axis=0)
        print(f'\n{dt} stream, rank 0 stage ms per pass: ' + ', '.join(f'{s} {v:.0f}' for s, v in zip(STAGES, st0)) + f'  (sum {st0.sum():.0f})')
    zz, rl = by.get(('stream', 'zero')), by.get(('stream', 'real'))
    if zz and rl:
        s_z = np.mean([[r['ranks'][0]['stage_ms'][s] for s in STAGES] for r in zz], axis=0)
        s_r = np.mean([[r['ranks'][0]['stage_ms'][s] for s in STAGES] for r in rl], axis=0)
        print('stage ratio real/zero: ' + ', '.join(f'{s} {a / b:.2f}' for s, a, b in zip(STAGES, s_r, s_z) if b > 0.5))
        # zero-data bias check: the indexer top-k takes a tie path on zero scores. Recompute R with the zero run's
        # a_idx replaced by the real run's a_idx (upper bound on the bias from that stage).
        i = STAGES.index('a_idx')
        adj = s_z.sum() - s_z[i] + s_r[i]
        print(f'R from rank-0 stage sums {s_r.sum() / s_z.sum():.3f}; with zero a_idx := real a_idx {s_r.sum() / adj:.3f}')
    pr = [r for r in R if r['probe']]
    if pr:
        print('\nprobe runs, true SM clock MHz per stage (rank 0; median over passes and layers):')
        for r in pr:
            m = r['ranks'][0]['mhz']
            print(f'  {r["data"]}: ' + ', '.join(f'{s} {m[s]:.0f}' for s in STAGES))

print('\n## Summary (stream unless noted)\n')
print('| run | regime | data | zero ms | data ms | R |')
print('|---|---|---|---|---|---|')
for s in summary:
    print(f'| {s[0]} | {s[1]} | {s[2]} | {s[3]:.0f} | {s[4]:.0f} | {s[5]:.3f} |')
