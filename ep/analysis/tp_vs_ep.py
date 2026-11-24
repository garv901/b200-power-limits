"""EP vs TP table from a tpcmp job directory (ep/jobs/tpcmp.sbatch): DIR/{ep,tp}_<model>/runs.jsonl.

For each model, skew, regime and arm: median pass time (same global batch: tokens_per_rank * ranks), urand / zero,
SM clock, time at the power limit, and (stream runs) energy per pass and per 1k tokens, summed over the ranks.
  python ep/analysis/tp_vs_ep.py DIR [--md OUT.md]
"""
import glob, json, os, statistics as st, sys
from collections import defaultdict


def load(d):
    rows = []
    for f in sorted(glob.glob(os.path.join(d, '*_*', 'runs.jsonl'))):
        arm = os.path.basename(os.path.dirname(f)).split('_')[0]
        for line in open(f):
            r = json.loads(line)
            r['arm'] = r.get('arm', arm)
            rows.append(r)
    return rows


def main():
    d = sys.argv[1]
    rows = load(d)
    g = defaultdict(list)
    for r in rows:
        g[(r['model'], r['skew'], r['imb'], r['regime'], r['arm'], r['data'])].append(r)

    def agg(rs):
        pm = st.median(max(a['pass_ms_med'] for a in r['ranks']) for r in rs)            # slowest rank = step time
        mhz = st.median(st.median(a['sm_mhz_med'] for a in r['ranks'] if a['sm_mhz_med']) for r in rs)
        viol = st.median(st.mean(a['viol_ms'] for a in r['ranks']) / r['wall_s'] / 10 for r in rs)  # % of wall time
        e = [sum(a['energy_j'] for a in r['ranks']) / r['passes'] for r in rs
             if r['regime'] == 'stream' and all(a['energy_j'] for a in r['ranks'])]
        return pm, mhz, viol, (st.median(e) if e else None), len(rs), rs[0]['tokens'] * len(rs[0]['ranks'])

    out = ['| model | skew | regime | arm | zero ms | urand ms | urand/zero | MHz urand | % time at limit (urand) | '
           'J/pass urand (4 GPUs) | J/1k tok urand | n |', '|' + '---|' * 12]
    keys = sorted({k[:5] for k in g})
    for (m, s, i, rg, arm) in keys:
        z, u = g.get((m, s, i, rg, arm, 'zero')), g.get((m, s, i, rg, arm, 'urand'))
        if not (z and u):
            continue
        zp, _, _, _, nz, T = agg(z)
        up, umhz, uv, ue, nu, _ = agg(u)
        ej = f'{ue:.0f}' if ue else '-'
        ek = f'{ue / T * 1000:.1f}' if ue else '-'
        out.append(f'| {m} | {s} {i} | {rg} | {arm} | {zp:.0f} | {up:.0f} | {up / zp:.3f} | {umhz:.0f} | {uv:.0f} | {ej} | {ek} | {nu}+{nz} |')
    # TP / EP step-time ratio
    out += ['', '| model | skew | regime | TP/EP zero | TP/EP urand |', '|---|---|---|---|---|']
    for (m, s, i, rg) in sorted({k[:4] for k in g}):
        ks = [(m, s, i, rg, arm, dd) for dd in ('zero', 'urand') for arm in ('tp', 'ep')]
        if not all(g.get(k) for k in ks):
            continue
        r = [agg(g[(m, s, i, rg, 'tp', dd)])[0] / agg(g[(m, s, i, rg, 'ep', dd)])[0] for dd in ('zero', 'urand')]
        out.append(f'| {m} | {s} {i} | {rg} | {r[0]:.3f} | {r[1]:.3f} |')
    txt = '\n'.join(out)
    print(txt)
    if '--md' in sys.argv:
        open(sys.argv[sys.argv.index('--md') + 1], 'w').write(txt + '\n')


if __name__ == '__main__':
    main()
