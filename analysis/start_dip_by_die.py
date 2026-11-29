"""T4 of plans/data_movement_energy.md: the start dip of the cdx light domains, grouped by die (no new GPU run for the dip).

Data: set cdx (job 24792, results/cross_domain_throttle.md) and the die of each clock domain per board from the topology row
of set mvc (kernel/movers.cu; JOB_MVC). For each board, arm (L1-L4, B0) and light domain d: dL_d = time-mean clock of domain d,
urand - zero (median over the 3 rounds), in windows after the M start. n_same / n_other = MMA SMs on the die of d / on the other die.
Fit per window over all (board, arm, light domain): dL = a + b_same * n_same/100 + b_other * n_other/100 (least squares).
Usage: cd analysis && LM_DATA=/scratch/garv901/b200pl/data python start_dip_by_die.py"""
import collections, glob, json, os
import numpy as np
from lmdata import DIRS, job, load
from cross_domain_throttle import wm

WIN = [(0, 0.3), (0.3, 1), (1, 2), (2, 10), (400, 1200)]
JB_MVC = os.environ.get('JOB_MVC', '26107')


def die_maps():
    m = {}
    for d in DIRS:
        for f in glob.glob(f'{d}/mvc_{JB_MVC}_r*.jsonl'):
            r = json.loads(open(f).readline())
            if r.get('mode') == 'topo': m[r['bus'][5:7]] = r['dom_die']
    return m


def main():
    dd = die_maps(); print('# die of D0..D7 per board (mvc topology rows):', {k: ''.join(map(str, v)) for k, v in sorted(dd.items())}, '\n')
    R = [r for r in load('cdx') if r['cfg'].get('arm', '') in ('L1', 'L2a', 'L2b', 'L2c', 'L3', 'L4', 'B0')]
    g = collections.defaultdict(list)   # (board, arm, d, data, win) -> values
    info = {}
    for r in R:
        b = r['gpu']
        if b not in dd: continue
        i = int(np.argmax(r['ph_batches'])); a = r['ph_start_ms'][i]
        H = r['mdom']; L = [d for d in range(8) if d not in H]
        for d in L:
            for w0, w1 in WIN: g[(b, r['cfg']['arm'], d, r['data'], (w0, w1))].append(wm(r, d, a + w0, a + w1))
            die = dd[b][d]
            ns = sum(len(r['doms'][h]) for h in H if dd[b][h] == die); no = sum(len(r['doms'][h]) for h in H if dd[b][h] != die)
            info[(b, r['cfg']['arm'], d)] = (ns, no, die)
    print('| window ms | n points | a (MHz) | b_same (MHz per 100 MMA SMs on own die) | b_other (MHz per 100 MMA SMs on other die) | R^2 |')
    print('|---|---|---|---|---|---|')
    pts_by = {}
    for w in WIN:
        X, Y, lab = [], [], []
        for (b, arm, d), (ns, no, die) in sorted(info.items()):
            u = g.get((b, arm, d, 'urand', w)); z = g.get((b, arm, d, 'zero', w))
            if not u or not z: continue
            dl = np.median(u) - np.median(z)
            if not np.isfinite(dl): continue
            X.append([1, ns / 100, no / 100]); Y.append(dl); lab.append((b, arm, d, ns, no, dl))
        X, Y = np.array(X), np.array(Y)
        c, *_ = np.linalg.lstsq(X, Y, rcond=None); r2 = 1 - ((Y - X @ c) ** 2).sum() / ((Y - Y.mean()) ** 2).sum()
        # bootstrap over boards
        boards = sorted({l[0] for l in lab}); rng = np.random.default_rng(0); bs = []
        for _ in range(2000):
            pick = rng.choice(boards, len(boards)); idx = [j for bb in pick for j, l in enumerate(lab) if l[0] == bb]
            cc, *_ = np.linalg.lstsq(X[idx], Y[idx], rcond=None); bs.append(cc)
        lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
        print(f'| {w[0]}-{w[1]} | {len(Y)} | {c[0]:.0f} [{lo[0]:.0f}, {hi[0]:.0f}] | {c[1]:.0f} [{lo[1]:.0f}, {hi[1]:.0f}] | {c[2]:.0f} [{lo[2]:.0f}, {hi[2]:.0f}] | {r2:.2f} |')
        pts_by[w] = lab
    print('\nBrackets: 95 % bootstrap over boards.\n')
    print('## dL per light domain, 0-0.3 ms (MHz, urand - zero)\n')
    print('| board | arm | light domain | die | MMA SMs own die | MMA SMs other die | dL 0-0.3 ms | dL 0.3-1 ms |')
    print('|---|---|---|---|---|---|---|---|')
    l2 = {(l[0], l[1], l[2]): l[5] for l in pts_by[(0.3, 1)]}
    for b, arm, d, ns, no, dl in sorted(pts_by[(0, 0.3)], key=lambda l: (l[1], l[0], l[2])):
        print(f'| {b} | {arm} | D{d} | {"XY"[info[(b, arm, d)][2]]} | {ns} | {no} | {dl:.0f} | {l2.get((b, arm, d), float("nan")):.0f} |')


if __name__ == '__main__':
    main()
