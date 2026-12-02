"""GEMV as the light work in the schedule tests (build/schedule kinds Yq/Zq/Yp/Zp), results/schedule_gemv.md.
Y = HBM GEMV (8 GB W, memory-bound), Z = L2 GEMV (32 MB W, clock-bound). Sets (jobs in lmdata.JOBS or JOB_<SET>):
qgabA / qgabB: A/B of the MMA loop (new build against the build of main). qgs: GEMV rates (calibration, rate vs SM count).
qgo (E1): order after a burst, HYZ against HZY; HGZ = 100 ms idle in the slot. qgy (E2): a ms of Y before Z in each cycle.
qgk (E3): SM split with a GEMV co-runner (S<n>-X against Ap-X; F controls as qn). qgt (E4): GEMV restart cost (qd shape) and time-chunking (qt shape).
Gains are T_ref / T_arm - 1. Cap-attributable part = (1 + urand gain) / (1 + zero gain) - 1. Claimable = same sign on all boards and |value| > 1 %.
Time per arm = last SM to finish. Medians per board over rounds; cells are median [min, max] over boards."""
import collections, sys
import numpy as np
from lmdata import F, job, table, h2
from schedule_shared_pools import load, per_board, ph
from schedule_light_corunner import gains, same, grp

KH, KG, KF, KY, KZ = (1, 3), (0,), (5, 6), (9, 11), (10, 12)   # MMA, idle, FFMA, Y, Z (quota and pool kinds)
GV_TILE = 16384
KINDS = (('H', KH), ('Y', KY), ('Z', KZ), ('G', KG), ('F', KF))
def yes(d): return 'yes' if same(d) else 'no'
def cells(M, key, fields):
    m = M.get(key)
    return None if not m else [F({b: v[f] for b, v in m.items()}, fm) for f, fm in fields]
def kind_sums(r, g=''):
    out = {}
    for nm, ks in KINDS:
        d, c = ph(r, ks, g)
        out[nm] = float(d.sum()) if len(d) else np.nan
        out[nm + 'clk'] = float(np.median(c)) if len(c) else np.nan
    return out


def ab():
    """A/B: the same rows on the new build/schedule (qgabA) and on the build of main (qgabB)."""
    A, B = load('qgabA'), load('qgabB')
    def fn(r):
        d, c = ph(r, KH); x, xc = ph(r, KF)
        return dict(T=r['total_ms'], H=float(d.sum()), Hclk=float(np.median(c)), Fd=float(x.sum()) if len(x) else np.nan)
    MA, MB = per_board(A, None, fn), per_board(B, None, fn)
    h2(f'A/B of the MMA loop (job {job("qgabA")}): new build (A) against main (B), B/A - 1 (%) per board')
    body = []
    for k in sorted(MA):
        if k not in MB: continue
        for f, nm in (('H', 'MMA phase ms (median SM)'), ('Hclk', 'MMA clock'), ('Fd', 'FFMA pool phase ms'), ('T', 'total ms')):
            d = {b: 100 * (MB[k][b][f] / MA[k][b][f] - 1) for b in MA[k] if b in MB[k] and MA[k][b][f] == MA[k][b][f]}
            if d: body.append([k[0], k[1], nm, F({b: MA[k][b][f] for b in d}, '%.1f'), F({b: MB[k][b][f] for b in d}, '%.1f'), F(d, '%+.2f')])
    table(['arm', 'data', 'quantity', 'A (new)', 'B (main)', 'B/A - 1 %'], body)


def qgs():
    """GEMV rates on a rested GPU: one long phase, three phases, pool; and the pool on n SMs (the other SMs idle)."""
    R = load('qgs')
    def fn(r):
        ks = r['ph_kind']; i = [j for j, k in enumerate(ks) if k in KY + KZ]
        t0 = r['ph_end_max_ms'][i[0] - 1] if i[0] else 0.0
        return dict(rate=sum(r['ph_work'][j] for j in i) / (r['ph_end_max_ms'][i[-1]] - t0) / 1e9, clk=float(np.median([r['ph_clk_med'][j] for j in i])))
    M = per_board([r for r in R if r['arm'][0] in 'YZ'], None, fn)
    h2(f'qgs (job {job("qgs")}): GEMV rate on a rested GPU (TB/s of W read, from the phase start to the last SM done)')
    body = []
    for a in ['Y1', 'Y3', 'Yp'] + [f'Yn{n}' for n in (16, 24, 36, 52, 64, 96)] + ['Z1', 'Zp'] + [f'Zn{n}' for n in (16, 24, 36, 52, 64, 96)]:
        c = cells(M, (a, 'urand'), (('rate', '%.2f'), ('clk', '%.0f')))
        if c:
            n = int(a[2:]) if a[1] == 'n' else 148
            body.append([a, n] + c + [F({b: v['rate'] * 1e3 / n for b, v in M[(a, 'urand')].items()}, '%.1f')])
    table(['row', 'SMs', 'rate TB/s', 'clock MHz', 'GB/s per SM'], body)


def qgo():
    R = load('qgo')
    M = per_board(R, None, lambda r: dict(T=r['total_ms'], E=r['energy_J'], **kind_sums(r)))
    arms = ('O1-HYZ', 'O1-HZY', 'O4-HYZ', 'O4-HZY', 'O4-HGZ')
    h2(f'qgo (job {job("qgo")}): total time and time per kind (sum over phases, median SM), per arm')
    body = []
    for a in arms:
        for dt in ('urand', 'zero'):
            c = cells(M, (a, dt), (('T', '%.1f'), ('H', '%.1f'), ('Y', '%.1f'), ('Z', '%.1f'), ('Hclk', '%.0f'), ('Yclk', '%.0f'), ('Zclk', '%.0f'), ('E', '%.0f')))
            if c: body.append([a, dt] + c)
    table(['arm', 'data', 'total ms', 'MMA ms', 'Y ms', 'Z ms', 'MMA clock', 'Y clock', 'Z clock', 'energy J'], body)
    h2('qgo: gain of Y-in-slot (HYZ) over Z-in-slot (HZY), T_HZY / T_HYZ - 1 (%)')
    body = []
    for ref, arm in (('O1-HZY', 'O1-HYZ'), ('O4-HZY', 'O4-HYZ')):
        u, z, cap = gains(M, ref, arm)
        if u and z: body.append([f'{arm} vs {ref}'] + [F(d, '%+.2f') for d in (u, z, cap)] + [yes(u), yes(cap), len(cap)])
    table(['pair', 'urand %', 'zero %', 'cap-attributable %', 'urand gain claimable', 'cap part claimable', 'boards'], body)
    h2('qgo: where the time goes, urand, HYZ minus HZY (ms)')
    body = []
    for ref, arm in (('O1-HZY', 'O1-HYZ'), ('O4-HZY', 'O4-HYZ')):
        a, b_ = M.get((arm, 'urand'), {}), M.get((ref, 'urand'), {})
        bs = [b for b in a if b in b_]
        if bs: body.append([f'{arm} - {ref}'] + [F({b: a[b][f] - b_[b][f] for b in bs}, '%+.2f') for f in ('Y', 'Z', 'H', 'T')])
    table(['pair', 'Y ms', 'Z ms', 'MMA ms', 'total ms'], body)
    extra(R, arms, 'qgo')


def extra(R, arms, s):
    """Each GEMV kind, urand against zero of the same arm: extra ms, clock ratio c, effective s = (1 - speed) / (1 - c)."""
    G = grp(R, lambda r: (np.array(r['ph_kind']), np.array(r['ph_dur_med_ms']), np.array(r['ph_clk_med'])))
    h2(f'{s}: extra time of each GEMV kind with urand against zero (sum over the phases of that kind), clock ratio and effective s')
    body = []
    for arm in arms:
        U, Z = G.get((arm, 'urand'), {}), G.get((arm, 'zero'), {})
        for nm, ks in (('Y', KY), ('Z', KZ)):
            ex, cs, se = {}, {}, {}
            for b in U:
                if b not in Z: continue
                du = np.median([x[1] for x in U[b]], 0); cu = np.median([x[2] for x in U[b]], 0)
                dz = np.median([x[1] for x in Z[b]], 0); cz = np.median([x[2] for x in Z[b]], 0)
                m = np.isin(U[b][0][0], ks)
                if not m.any(): continue
                ex[b] = float((du[m] - dz[m]).sum()); c = float((cu[m] * dz[m]).sum() / (cz[m] * dz[m]).sum()); cs[b] = c
                sp = float(dz[m].sum() / du[m].sum()); se[b] = (1 - sp) / (1 - c) if c < 0.98 else np.nan
            if ex: body.append([arm, nm, F(ex, '%+.2f'), F(cs, '%.3f'), F(se, '%.2f')])
    table(['arm', 'kind', 'extra ms (urand - zero)', 'c = clock urand / zero (time-weighted)', 'effective s'], body)
    print('\nEffective s is not computed when c > 0.98 (the clock cut is too small to fit s).')


def qgy():
    R = load('qgy')
    M = per_board(R, None, lambda r: dict(T=r['total_ms'], E=r['energy_J'], **kind_sums(r)))
    arms = [f'Y{a}' for a in (0, 25, 50, 100, 200)]
    h2(f'qgy (job {job("qgy")}): a ms of Y before Z in each of 4 cycles (H, Y a, Z, Y 200 - a); time per kind (sum, median SM)')
    body = []
    for a in arms:
        for dt in ('urand', 'zero'):
            c = cells(M, (a, dt), (('T', '%.1f'), ('H', '%.1f'), ('Y', '%.1f'), ('Z', '%.1f'), ('Zclk', '%.0f'), ('E', '%.0f')))
            if c: body.append([a, dt] + c)
    table(['arm', 'data', 'total ms', 'MMA ms', 'Y ms', 'Z ms', 'Z clock', 'energy J'], body)
    h2('qgy: gain over Y0 (Z right after the burst), T_Y0 / T_arm - 1 (%)')
    body = []
    for a in arms[1:]:
        u, z, cap = gains(M, 'Y0', a)
        if u and z: body.append([a] + [F(d, '%+.2f') for d in (u, z, cap)] + [yes(u), yes(cap), len(cap)])
    table(['arm', 'urand %', 'zero %', 'cap-attributable %', 'urand gain claimable', 'cap part claimable', 'boards'], body)
    extra(R, arms, 'qgy')


def qgk():
    R = load('qgk')
    def fn(r):
        d0, c0 = ph(r, KH)
        return dict(T=r['total_ms'], E=r['energy_J'], Hclk=float(np.median(c0)) if len(c0) else np.nan)
    M = per_board(R, None, fn)
    ns = ('S64', 'S80', 'S96', 'S112', 'S128')
    h2(f'qgk (job {job("qgk")}): total time, MMA clock (group 0) and energy per arm')
    body = []
    for x, arms in (('Y', ('Ap',) + ns), ('Z', ('Ap',) + ns), ('F', ('Ap', 'S96'))):
        for a in arms:
            for dt in ('urand', 'zero'):
                c = cells(M, (f'{a}-{x}', dt), (('T', '%.1f'), ('Hclk', '%.0f'), ('E', '%.0f')))
                if c: body.append([f'{a}-{x}', dt] + c)
    table(['arm', 'data', 'total ms', 'MMA clock MHz', 'energy J'], body)
    h2('qgk: gain of the split over Ap-X, T_Ap / T_S - 1 (%), and the cap-attributable part')
    body = []
    for x, arms in (('Y', ns), ('Z', ns), ('F', ('S96',))):
        for a in arms:
            u, z, cap = gains(M, f'Ap-{x}', f'{a}-{x}')
            if not u or not z: continue
            ea = {b: 100 * (M[(f'Ap-{x}', 'urand')][b]['E'] / M[(f'{a}-{x}', 'urand')][b]['E'] - 1) for b in u}
            hc = {b: v['Hclk'] for b, v in M[(f'{a}-{x}', 'urand')].items()}
            body.append([f'{a}-{x}'] + [F(d, '%+.2f') for d in (u, z, cap)] + [yes(u), yes(cap), F(hc), F(ea, '%+.1f'), len(cap)])
    table(['arm', 'urand %', 'zero %', 'cap-attributable %', 'urand gain claimable', 'cap part claimable', 'MMA clock urand MHz', 'energy Ap/S - 1 urand %', 'boards'], body)
    print('\nEnergy counter is coarse (about +-50 J per launch).')
    qgk_timeline(R, ns)


def qgk_timeline(R, ns):
    """Split arms: when each group finishes, who does which work, and the clock and per-SM rate of each group."""
    def fn(r):
        n0 = r['nh']; n1 = 148 - n0; P = r['poolH']; X = (r['poolY_t'] + r['poolZ_t']) * GV_TILE or r['poolF']
        out = dict(T=r['total_ms'], Hdone=r['ph_end_max_ms'][0], Hclk=r['ph_clk_med'][0], Hrate=r['ph_work'][0] / r['ph_dur_med_ms'][0] / n0,
                   tailclk=r['ph_clk_med'][1], tail=r['total_ms'] - r['ph_end_max_ms'][0])
        if n1:
            out.update(Xdone1=r['g1_ph_end_max_ms'][0], Xclk1=r['g1_ph_clk_med'][0], Xrate1=r['g1_ph_work'][0] / r['g1_ph_dur_med_ms'][0] / n1,
                       Xshare1=100 * r['g1_ph_work'][0] / X, Hshare1=100 * r['g1_ph_work'][1] / P)
        else:
            out.update(Xclk1=r['ph_clk_med'][1], Xrate1=r['ph_work'][1] / r['ph_dur_med_ms'][1] / 148)
        return out
    G = grp(R, fn)
    M = {k: {b: {f: float(np.median([x.get(f, np.nan) for x in v])) for f in v[0]} for b, v in bb.items()} for k, bb in G.items()}
    h2('qgk: split timeline. MMA group (group 0) and co-runner group (group 1); times from the launch start (ms)')
    body = []
    for x, arms in (('Y', ns), ('Z', ns), ('F', ('S96',))):
        for a in arms:
            for dt in ('urand', 'zero'):
                c = cells(M, (f'{a}-{x}', dt), (('T', '%.1f'), ('Hdone', '%.1f'), ('Xdone1', '%.1f'), ('tail', '%.1f'), ('Xshare1', '%.0f'), ('Hshare1', '%.1f')))
                if c: body.append([f'{a}-{x}', dt] + c)
    table(['arm', 'data', 'total ms', 'MMA pool done', 'co-runners done with X', 'tail after MMA pool (all SMs on X)', 'X done by co-runners %', 'MMA done by co-runners %'], body)
    h2('qgk: clock and per-SM rate of each group. MMA: group 0 Hp phase. X: co-runners (split) or all 148 SMs after the MMA (Ap)')
    body = []
    for x, arms in (('Y', ('Ap',) + ns), ('Z', ('Ap',) + ns), ('F', ('Ap', 'S96'))):
        for a in arms:
            for dt in ('urand', 'zero'):
                c = cells(M, (f'{a}-{x}', dt), (('Hclk', '%.0f'), ('Hrate', '%.1f'), ('Xclk1', '%.0f'), ('Xrate1', '%.4g'), ('tailclk', '%.0f')))
                if c: body.append([f'{a}-{x}', dt] + c)
    table(['arm', 'data', 'MMA clock MHz', 'MMA batches / ms / SM', 'X clock MHz', 'X work / ms / SM', 'X clock, group 0 after the MMA MHz'], body)
    print('\nX work units: GEMV = bytes of W read, FFMA = units (4 x 256 FFMA per lane, one warp).')


def qgt():
    R = load('qgt')
    def fn(r):
        d, c = ph(r, KY); dh, ch = ph(r, KH)
        return dict(Y=float(d.sum()), first=float(d[0]) if len(d) else np.nan, last=float(np.median(d[-5:])) if len(d) else np.nan,
                    clk=float(np.median(c)) if len(c) else np.nan, Hclk=float(np.median(ch)) if len(ch) else np.nan, T=r['total_ms'])
    M = per_board(R, None, fn)
    h2(f'qgt (job {job("qgt")}): Y GEMV restart cost. Y time (sum over 15 chunks, median SM) and extra time per chunk against one long Y (Y1)')
    body = []
    for arm in ('Y1', 'YG0', 'YG1', 'YG5', 'YG20', 'YH5', 'YH20'):
        for dt in ('zero', 'urand'):
            m, ref = M.get((arm, dt)), M.get(('Y1', dt))
            if not m or not ref: continue
            ex = {b: (m[b]['Y'] - ref[b]['Y']) / (15 if arm != 'Y1' else 1) for b in m if b in ref}
            body.append([arm, dt, F({b: v['Y'] for b, v in m.items()}, '%.1f'), F(ex, '%+.3f'), F({b: v['first'] for b, v in m.items()}, '%.2f'),
                         F({b: v['last'] for b, v in m.items()}, '%.2f'), F({b: v['clk'] for b, v in m.items()}), F({b: v['Hclk'] for b, v in m.items()})])
    table(['arm', 'data', 'Y ms (sum)', 'extra ms per chunk', 'first chunk ms', 'last 5 chunks ms (median)', 'Y clock MHz', 'MMA-gap clock MHz'], body)
    M2 = per_board(R, None, lambda r: dict(T=r['total_ms'], E=r['energy_J'], **kind_sums(r)))
    h2('qgt: time-chunking. Total time and time per kind (sum, median SM)')
    body = []
    for x in ('Y', 'Z'):
        for a in ('A', 'B10', 'B20'):
            for dt in ('urand', 'zero'):
                c = cells(M2, (f'{a}-{x}', dt), (('T', '%.1f'), ('H', '%.1f'), (x, '%.1f'), ('Hclk', '%.0f'), (x + 'clk', '%.0f'), ('E', '%.0f')))
                if c: body.append([f'{a}-{x}', dt] + c)
    table(['arm', 'data', 'total ms', 'MMA ms', 'GEMV ms', 'MMA clock', 'GEMV clock', 'energy J'], body)
    h2('qgt: time-chunking against A (all MMA, then all GEMV), T_A / T_B - 1 (%)')
    body = []
    for x in ('Y', 'Z'):
        for a in ('B10', 'B20'):
            u, z, cap = gains(M2, f'A-{x}', f'{a}-{x}')
            if u and z: body.append([f'{a}-{x}'] + [F(d, '%+.2f') for d in (u, z, cap)] + [yes(u), yes(cap), len(cap)])
    table(['arm', 'urand %', 'zero %', 'cap-attributable %', 'urand gain claimable', 'cap part claimable', 'boards'], body)


if __name__ == '__main__':
    for s in (sys.argv[1:] or ('ab', 'qgs', 'qgo', 'qgy', 'qgk', 'qgt')): globals()[s]()
