"""GEMV reuse sweep (plans/gemv_reuse_sweep.md): Y kinds with rk=<k> rw=<MB> read W as windows of rw MB, each window k times.
k = 1 is a stream (as Y), large k is L2-resident (as Z). Sets (jobs in lmdata.JOBS or JOB_<SET>):
qrs: smoke and calibration on a rested GPU: rate vs k, window size at k = 64, rate vs SM count, quota mode, one MMA split row.
qrk: SM split with an Rk co-runner (Ap-Rk sequential, S64/S96-Rk split, shared pools); Yp / Zp end points (Ap, S96) in the same job.
qrt: time-chunking with Rk (quota mode): A (all MMA, then all Rk) and B10 (60 MMA chunks of ~10 ms, Rk between).
Gains are T_ref / T_arm - 1. Cap-attributable part = (1 + urand gain) / (1 + zero gain) - 1. Claimable = same sign on all boards and |value| > 1 %.
Rate = bytes of W used (k passes count k times) / (phase start to the last SM done). HBM rate = rate / k (one read per window).
Medians per board over rounds; cells are median [min, max] over boards."""
import sys
import numpy as np
from lmdata import F, job, table, h2
from schedule_shared_pools import load, per_board
from schedule_shared_pools import ph
from schedule_light_corunner import gains, same
from schedule_gemv import KY, KZ, KH, cells, kind_sums

KS = (1, 2, 3, 4, 8, 16, 64)
def yes(d): return 'yes' if same(d) else 'no'


def gemv_rate(r):
    ks = r['ph_kind']; i = [j for j, k in enumerate(ks) if k in KY + KZ]
    t0 = r['ph_end_max_ms'][i[0] - 1] if i[0] else 0.0
    return dict(rate=sum(r['ph_work'][j] for j in i) / (r['ph_end_max_ms'][i[-1]] - t0) / 1e9, clk=float(np.median([r['ph_clk_med'][j] for j in i])),
                T=r['total_ms'], E=r['energy_J'], P=r['energy_J'] / r['total_ms'] * 1e3)


def qrs():
    R = load('qrs')
    bad = [r['arm'] for r in R if r['poolY_t'] and r['poolY_end_t'] < r['poolY_t']]
    print(f'rows {len(R)}, boards {sorted({r["gpu"] for r in R})} (reset_ok rows only), pools not emptied: {bad or "none"}')
    M = per_board([r for r in R if not r['arm'].startswith('S')], None, gemv_rate)
    def rows(arms, n_of=lambda a: 148, k_of=lambda a: 1):
        body = []
        for a in arms:
            c = cells(M, (a, 'urand'), (('rate', '%.2f'), ('clk', '%.0f'), ('P', '%.0f')))
            if not c: continue
            n, k = n_of(a), k_of(a)
            body.append([a, n, k] + c + [F({b: v['rate'] / k for b, v in M[(a, 'urand')].items()}, '%.2f'), F({b: v['rate'] * 1e3 / n for b, v in M[(a, 'urand')].items()}, '%.1f')])
        table(['row', 'SMs', 'k', 'rate TB/s (W used)', 'clock MHz', 'mean power W', 'HBM rate TB/s (rate / k)', 'GB/s per SM'], body)
    K = (1, 2, 4, 8, 16, 64)
    h2(f'qrs (job {job("qrs")}): rate vs reuse k on 148 rested SMs (window 32 MB); Yp and Zp are the end points')
    rows(['Yp'] + [f'R{k}' for k in K] + ['Zp'], k_of=lambda a: int(a[1:]) if a[0] == 'R' else (1 if a == 'Yp' else np.inf))
    h2('qrs: window size at k = 64 (where the window stops fitting in L2)')
    rows([f'R64w{w}' for w in (8, 16)] + ['R64'] + [f'R64w{w}' for w in (64, 96, 128, 192)], k_of=lambda a: 64)
    h2('qrs: rate vs SM count (pool on n SMs, the others idle), window 32 MB')
    rows([f'R{k}n{n}' for k in (1, 4, 16) for n in (52, 84)], n_of=lambda a: int(a.split('n')[1]), k_of=lambda a: int(a[1:].split('n')[0]))
    h2('qrs: quota mode (each CTA reads its slice of each window) against pool mode')
    rows(['Rq4', 'R4', 'Rq16', 'R16'], k_of=lambda a: int(a.lstrip('Rq')))
    S = [r for r in R if r['arm'].startswith('S')]
    if S:
        MS = per_board(S, None, lambda r: dict(T=r['total_ms'], **kind_sums(r)))
        h2('qrs: split path check, S96-R16 (MMA on 96 SMs, R16 on 52; shared pools)')
        body = []
        for dt in ('urand', 'zero'):
            c = cells(MS, ('S96-R16', dt), (('T', '%.1f'), ('Hclk', '%.0f')))
            if c: body.append(['S96-R16', dt] + c)
        table(['arm', 'data', 'total ms', 'MMA clock MHz'], body)


def split_fn(r):
    d0, c0 = ph(r, KH)
    out = dict(T=r['total_ms'], E=r['energy_J'], Hclk=float(np.median(c0)) if len(c0) else np.nan)
    if r['nh'] < 148:
        out.update(Xclk=r['g1_ph_clk_med'][0], Xdone=r['g1_ph_end_max_ms'][0], Hdone=r['ph_end_max_ms'][0],
                   Xrate=r['g1_ph_work'][0] / r['g1_ph_dur_med_ms'][0] / (148 - r['nh']) / 1e6)   # GB/s per SM
    else:
        out.update(TM=r['ph_end_max_ms'][0], TX=r['total_ms'] - r['ph_end_max_ms'][0], Xclk=r['ph_clk_med'][1])
    return out


def qrk():
    R = load('qrk')
    M = per_board(R, None, split_fn)
    print(f'rows {len(R)}, boards {sorted({r["gpu"] for r in R})}, pools not emptied: {[r["arm"] for r in R if r["poolY_end_t"] < r["poolY_t"] or r["poolZ_end_t"] < r["poolZ_t"]] or "none"}')
    XS = [f'R{k}' for k in KS] + ['Y', 'Z']
    h2(f'qrk (job {job("qrk")}): total time, MMA clock (group 0), co-runner clock (group 1) and energy per arm')
    body = []
    for x in XS:
        for a in ('Ap', 'S64', 'S96'):
            for dt in ('urand', 'zero'):
                c = cells(M, (f'{a}-{x}', dt), (('T', '%.1f'), ('Hclk', '%.0f'), ('Xclk', '%.0f'), ('E', '%.0f')))
                if c: body.append([f'{a}-{x}', dt] + c)
    table(['arm', 'data', 'total ms', 'MMA clock MHz', 'GEMV clock MHz', 'energy J'], body)
    h2('qrk: gain of the split over Ap-X, T_Ap / T_S - 1 (%), and the cap-attributable part')
    body = []
    for x in XS:
        for a in ('S64', 'S96'):
            u, z, cap = gains(M, f'Ap-{x}', f'{a}-{x}')
            if not u or not z: continue
            ea = {b: 100 * (M[(f'Ap-{x}', 'urand')][b]['E'] / M[(f'{a}-{x}', 'urand')][b]['E'] - 1) for b in u}
            body.append([f'{a}-{x}'] + [F(d, '%+.2f') for d in (u, z, cap)] + [yes(u), yes(cap),
                         F({b: v['Hclk'] for b, v in M[(f'{a}-{x}', 'urand')].items()}), F({b: v['Xrate'] for b, v in M[(f'{a}-{x}', 'urand')].items()}, '%.1f'),
                         F(ea, '%+.1f'), len(cap)])
    table(['arm', 'urand %', 'zero %', 'cap-attributable %', 'urand gain claimable', 'cap part claimable', 'MMA clock urand MHz',
           'GEMV GB/s per SM urand', 'energy Ap/S - 1 urand %', 'boards'], body)
    print('\nEnergy counter is coarse (about +-50 J per launch). Y = plain Yp (the k = 1 end point), Z = plain Zp (the large-k end point).')
    # split model, zero data: the rested rate on 148 - n SMs (qrs, board 1B) and the Ap phase times of the same board set
    Q = per_board([r for r in load('qrs') if r['arm'][0] == 'R' and 'w' not in r['arm']], None, gemv_rate)
    qr = {a[0]: float(np.median([v['rate'] for v in bb.values()])) for a, bb in Q.items()}
    h2('qrk: split model for zero data (no cap): each group drains its own pool at its rested rate, then helps the other')
    body = []
    for k in (1, 4, 16):
        ap = M.get((f'Ap-R{k}', 'zero'))
        if not ap or f'R{k}' not in qr: continue
        TM = float(np.median([v['TM'] for v in ap.values()])); TX = float(np.median([v['TX'] for v in ap.values()])); r148 = qr[f'R{k}']; WX = TX * r148
        for n in (64, 96):
            m = 148 - n; rm = qr.get(f'R{k}n{m}')
            if rm is None: continue
            tx, tm = WX / rm, TM * 148 / n
            T = tx + (1 - tx / tm) * TM if tx < tm else tm + (WX - rm * tm) / r148
            meas = M.get((f'S{n}-R{k}', 'zero'))
            mg = {b: 100 * (ap[b]['T'] / meas[b]['T'] - 1) for b in meas if b in ap} if meas else {}
            body.append([f'S{n}-R{k}', f'{tx:.0f}', f'{T:.0f}', f'{100 * ((TM + TX) / T - 1):+.1f}', F(mg, '%+.1f')])
    table(['arm', 'model: GEMV group done ms', 'model total ms', 'model gain %', 'measured gain % (zero)'], body)


def qrt():
    R = load('qrt')
    M = per_board(R, None, lambda r: dict(T=r['total_ms'], E=r['energy_J'], **kind_sums(r)))
    h2(f'qrt (job {job("qrt")}): time-chunking with Rk. Total time and time per kind (sum, median SM)')
    body = []
    for k in (1, 4, 16):
        for a in ('A', 'B10'):
            for dt in ('urand', 'zero'):
                c = cells(M, (f'{a}-R{k}', dt), (('T', '%.1f'), ('H', '%.1f'), ('Y', '%.1f'), ('Hclk', '%.0f'), ('Yclk', '%.0f'), ('E', '%.0f')))
                if c: body.append([f'{a}-R{k}', dt] + c)
    table(['arm', 'data', 'total ms', 'MMA ms', 'GEMV ms', 'MMA clock', 'GEMV clock', 'energy J'], body)
    h2('qrt: time-chunking against A (all MMA, then all GEMV), T_A / T_B10 - 1 (%)')
    body = []
    for k in (1, 4, 16):
        u, z, cap = gains(M, f'A-R{k}', f'B10-R{k}')
        if u and z: body.append([f'B10-R{k}'] + [F(d, '%+.2f') for d in (u, z, cap)] + [yes(u), yes(cap), len(cap)])
    table(['arm', 'urand %', 'zero %', 'cap-attributable %', 'urand gain claimable', 'cap part claimable', 'boards'], body)


if __name__ == '__main__':
    for s in (sys.argv[1:] or ('qrs', 'qrk', 'qrt')): globals()[s]()
