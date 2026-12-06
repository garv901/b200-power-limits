"""The figures of the doc ("The Missing Term in Speed of Light"), section 6: MMA colocated with a GEMV (L2 GEMV = Z, HBM GEMV = Y),
against running in sequence, and the numbers that the doc takes from them. Sections 1-5: doc_figs.py.
Data: the tables that analysis/schedule_gemv.py prints (default: results/schedule_gemv.md; qgk = job 25766 on 7 boards, qgs = job 25762).
For your own jobs: JOB_QGK=<id> ... python schedule_gemv.py > <file>, then SCHEDULE_GEMV_MD=<file> JOB_QGK=<id> python doc_figs_colocation.py.
Medians over boards; bars and bands = min / max board. The energy figure reads the raw qgk rows (LM_DATA).
Output: results/fig/doc/ (figures, numbers_colocation.json); the printed numbers are in results/doc_figs.md.

fig1_gemv_rate_vs_sms     GEMV read rate on a rested GPU against the number of SMs that run it (qgs).
fig2_coloc_vs_sequential  Sequential (MMA on 148 SMs, then GEMV) against colocated (MMA on 96 SMs, GEMV on 52), HBM and L2 GEMV.
fig2_l2_coloc             The same, L2 GEMV only.
fig2_2_l2_coloc_sweep     Every split of the L2 GEMV job: time without the cap + extra time from the cap; MMA clock (doc Figure 7).
fig3_coloc_sweep, fig3_l2_sweep   Gain of colocation against sequential, by the number of MMA SMs, random and zero data.
fig4_l2_time_energy       Speed-up against extra energy for each L2 GEMV split, pooled launches (doc Figure 9; text calls it Figure 10).
fig0_coloc_schematic      The two schedules as blocks (doc Figure 6). The MMA/GEMV split inside the sequential bar is illustrative.
derived                   Numbers the doc computes from the tables: cap part per split, MMA work per ms per SM against sequential.
Run: cd analysis && LM_DATA=<dir> python doc_figs_colocation.py"""
import os, re, json, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.environ.get('SCHEDULE_GEMV_MD') or os.path.join(HERE, '..', 'results', 'schedule_gemv.md')
OUT = os.path.join(HERE, '..', 'results', 'fig', 'doc'); os.makedirs(OUT, exist_ok=True)
INK, INK2, GRID = '#111111', '#666666', '#e6e6e6'
BLUE, PURPLE = '#2a78d6', '#5600b3'
HBM_C, L2_C = BLUE, PURPLE
HBM_L, L2_L = '#bcd6f3', '#d5c2ec'     # light tints for the no-cap part
plt.rcParams.update({'font.family': 'Inter', 'font.size': 11, 'figure.facecolor': 'white', 'axes.facecolor': 'white',
                     'savefig.facecolor': 'white', 'axes.edgecolor': '#bbbbbb', 'axes.labelcolor': '#444444',
                     'xtick.color': INK2, 'ytick.color': INK2, 'axes.grid': True, 'axes.grid.axis': 'y', 'grid.color': GRID,
                     'grid.linewidth': 0.8, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.spines.left': False,
                     'ytick.left': False, 'lines.linewidth': 2, 'legend.frameon': False, 'text.color': INK})
NUM = {}


def num(s):
    """'+4.50 [+3.86, +4.76]' -> [median, min, max]"""
    xs = [float(m) for m in re.findall(r'[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?', s)]
    return xs[:3] if len(xs) >= 3 else [xs[0]] * 3


def table(head):
    out, on, seen = [], False, False
    for l in open(SRC):
        if l.startswith(head): on = True; continue
        if not on: continue
        if l.startswith('|'):
            seen = True
            if not set(l.strip()) <= set('|- '): out.append([x.strip() for x in l.strip().strip('|').split('|')])
        elif seen:
            break
    return out[1:]


def save(fig, name):
    p = os.path.join(OUT, name); fig.savefig(p, dpi=200, bbox_inches='tight', pad_inches=0.15); plt.close(fig); print(p)


QGS = {r[0]: r for r in table('## qgs (job ')}
T = {(r[0], r[1]): r for r in table('## qgk (job ')}          # arm, data -> total ms, MMA clock, energy
G = {r[0]: r for r in table('## qgk: gain of the split')}


def fig1():
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ns = [16, 24, 36, 52, 64, 96, 148]
    for k, c, lab in [('Z', L2_C, 'L2 GEMV'), ('Y', HBM_C, 'HBM GEMV')]:
        r = [num(QGS[f'{k}n{n}' if n < 148 else f'{k}p'][2])[0] for n in ns]
        NUM[f'rate_{k}'] = dict(zip(ns, r))
        ax.plot(ns, r, 'o-', color=c, ms=5, label=lab)
        ax.text(150, r[-1], f'  {lab}\n  {r[-1]:.1f} TB/s', color=c, va='center', fontsize=10)
    y52, yall = NUM['rate_Y'][52], NUM['rate_Y'][148]
    ax.annotate(f'35 % of the SMs already give\n{100 * y52 / yall:.0f} % of the full HBM GEMV rate', xy=(52, y52), xytext=(70, 2.2),
                color=HBM_C, fontsize=9, arrowprops=dict(arrowstyle='-', color=HBM_C, lw=0.8))
    ax.axvline(52, color=INK2, lw=0.8, ls='--', ymax=0.95)
    ax.text(54, 11.6, '52 SMs: GEMV share\nwhen colocated', color=INK2, fontsize=9, va='top')
    ax.set_xlim(0, 148); ax.set_ylim(0, 12.5); ax.set_xticks([0, 16, 36, 52, 64, 96, 148])
    ax.set_xlabel('SMs that run the GEMV (the other SMs are idle)'); ax.set_ylabel('GEMV read rate (TB/s)')
    save(fig, 'fig1_gemv_rate_vs_sms.png')


def fig2():
    rows = [('L2 GEMV', 'Ap-Z', 'S96-Z', L2_C, L2_L), ('HBM GEMV', 'Ap-Y', 'S96-Y', HBM_C, HBM_L)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.3), gridspec_kw={'width_ratios': [1.35, 1.15]})
    x, xt, xl = 0.0, [], []
    for name, seq, col, c, cl in rows:
        for arm, lab in [(seq, 'sequential'), (col, 'colocated')]:
            z = num(T[(arm, 'zero')][2]); u = num(T[(arm, 'urand')][2])
            a.bar(x, z[0], 0.7, color=cl); a.bar(x, u[0] - z[0], 0.7, bottom=z[0], color=c)
            a.errorbar(x, u[0], yerr=[[u[0] - u[1]], [u[2] - u[0]]], fmt='none', ecolor=INK2, elinewidth=0.9, capsize=2)
            a.text(x, z[0] / 2, f'{z[0]:.0f}', ha='center', va='center', fontsize=9, color=INK)
            a.text(x, (z[0] + u[0]) / 2, f'+{u[0] - z[0]:.0f}', ha='center', va='center', fontsize=9.5, color='white', fontweight='bold')
            a.text(x, u[2] + 12, f'{u[0]:.0f} ms', ha='center', va='bottom', fontsize=9, color=INK)
            mc = num(T[(arm, 'urand')][3])
            b.bar(x, mc[0], 0.7, color=c)
            b.errorbar(x, mc[0], yerr=[[mc[0] - mc[1]], [mc[2] - mc[0]]], fmt='none', ecolor=INK2, elinewidth=0.9, capsize=2)
            b.text(x, mc[2] + 8, f'{mc[0]:.0f}', ha='center', va='bottom', fontsize=9)
            NUM[f'{arm}'] = dict(zero_ms=z[0], urand_ms=u[0], cap_ms=round(u[0] - z[0], 1), mma_clock=mc[0])
            xt.append(x); xl.append(f'{lab}'); x += 0.85
        a.text(x - 1.275, -175, name, ha='center', color=c, fontsize=10.5, fontweight='bold')
        b.text(x - 1.275, 1225, name, ha='center', color=c, fontsize=10.5, fontweight='bold')
        x += 0.6
    for ax in (a, b):
        ax.set_xticks(xt); ax.set_xticklabels(xl, fontsize=9)
    a.set_ylim(0, 1150); a.set_ylabel('total time (ms)')
    from matplotlib.patches import Patch
    a.legend(handles=[Patch(color='#d9d9d9', label='time with no cap (zero data)'),
                      Patch(color='#555555', label='time the cap adds (random − zero)')],
             loc='upper left', fontsize=9, ncol=2, bbox_to_anchor=(0, 1.12))
    zc = num(T[('Ap-Z', 'zero')][3])[0]
    b.axhline(zc, color=INK2, ls='--', lw=1); b.text(xt[-1] + 0.45, zc + 8, 'zero data', color=INK2, fontsize=9, ha='right', va='bottom')
    b.set_ylim(1300, 1900); b.set_ylabel('MMA clock, random data (MHz)')
    fig.text(0.02, -0.02, 'sequential: MMA on 148 SMs, then the GEMV on 148 SMs.   colocated: MMA on 96 SMs and the GEMV on 52 SMs at the same time.',
             fontsize=9, color=INK2)
    fig.tight_layout(w_pad=3)
    save(fig, 'fig2_coloc_vs_sequential.png')


def fig3():
    ns = [64, 80, 96, 112, 128]
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    for k, c, lab in [('Z', L2_C, 'L2 GEMV'), ('Y', HBM_C, 'HBM GEMV')]:
        U = np.array([num(G[f'S{n}-{k}'][1]) for n in ns]); Z = np.array([num(G[f'S{n}-{k}'][2]) for n in ns])
        ax.fill_between(ns, U[:, 1], U[:, 2], color=c, alpha=0.12, lw=0)
        ax.plot(ns, U[:, 0], 'o-', color=c, ms=5, label=f'{lab}, random data (cap)')
        ax.plot(ns, Z[:, 0], 'o--', color=c, ms=5, mfc='white', label=f'{lab}, zero data (no cap)')
        NUM[f'sweep_{k}'] = dict(n=ns, urand=U[:, 0].tolist(), zero=Z[:, 0].tolist())
    ax.axhline(0, color=INK, lw=1)
    ax.set_xticks(ns); ax.set_xlabel('SMs that run MMA (the others run the GEMV)')
    ax.set_ylabel('faster than sequential (%)'); ax.set_ylim(-2, 14)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=9)
    save(fig, 'fig3_coloc_sweep.png')


NOCAP_C, CAP_C, RED = '#cfcfcf', '#e04a4a', '#e04a4a'


def fig2_l2(name='fig2_l2_coloc.png'):   # fig2_1_l2_coloc.png: grid lines behind the bars (fig2_l2_coloc.png = original)
    """L2 GEMV only. Left: time without the cap (zero data, grey) + extra time from the cap (random - zero, red).
    Right: MMA clock with random data; dashed line = MMA clock with zero data."""
    arms = [('Ap-Z', 'sequential'), ('S96-Z', 'colocated')]
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.6, 4.2), gridspec_kw={'width_ratios': [1.15, 1]})
    for x, (arm, lab) in enumerate(arms):
        z = num(T[(arm, 'zero')][2]); u = num(T[(arm, 'urand')][2]); mc = num(T[(arm, 'urand')][3])
        a.bar(x, z[0], 0.6, color=NOCAP_C)
        a.bar(x, u[0] - z[0], 0.6, bottom=z[0], color=CAP_C)
        a.errorbar(x, u[0], yerr=[[u[0] - u[1]], [u[2] - u[0]]], fmt='none', ecolor=INK2, elinewidth=0.9, capsize=2)
        a.text(x, z[0] / 2, f'{z[0]:.0f} ms', ha='center', va='center', fontsize=10, color=INK)
        a.text(x, (z[0] + u[0]) / 2, f'+{u[0] - z[0]:.0f} ms', ha='center', va='center', fontsize=10, color='white', fontweight='bold')
        a.text(x, u[2] + 10, f'total {u[0]:.0f} ms', ha='center', va='bottom', fontsize=9.5, color=INK)
        b.bar(x, mc[0], 0.6, color=PURPLE)
        b.errorbar(x, mc[0], yerr=[[mc[0] - mc[1]], [mc[2] - mc[0]]], fmt='none', ecolor=INK2, elinewidth=0.9, capsize=2)
        b.text(x, mc[2] + 8, f'{mc[0]:.0f} MHz', ha='center', va='bottom', fontsize=9.5)
    for ax in (a, b):
        ax.set_xticks([0, 1]); ax.set_xticklabels([l for _, l in arms], fontsize=10); ax.set_xlim(-0.6, 1.6)
    a.set_ylim(0, 1120); a.set_ylabel('total time (ms)')
    from matplotlib.patches import Patch
    a.legend(handles=[Patch(color=NOCAP_C, label='time without the cap (zero data)'),
                      Patch(color=CAP_C, label='extra time from the cap (random − zero data)')],
             loc='upper left', fontsize=9, bbox_to_anchor=(0, 1.2))
    zc = num(T[('Ap-Z', 'zero')][3])[0]
    b.axhline(zc, color=INK2, ls='--', lw=1); b.text(1.55, zc + 8, f'zero data: {zc:.0f} MHz', color=INK2, fontsize=9, ha='right', va='bottom')
    b.set_ylim(1300, 1900); b.set_ylabel('MMA clock, random data (MHz)')
    if name != 'fig2_l2_coloc.png':
        for ax in (a, b): ax.set_axisbelow(True)
    fig.tight_layout(w_pad=3)
    save(fig, name)


def fig3_l2():
    """L2 GEMV only. Left: gain of colocation over sequential by number of MMA SMs, random and zero data.
    Right: MMA clock with random data. 148 MMA SMs = the sequential schedule (gain 0 by definition)."""
    ns = [64, 80, 96, 112, 128]
    U = np.array([num(G[f'S{n}-Z'][1]) for n in ns]); Z = np.array([num(G[f'S{n}-Z'][2]) for n in ns])
    C = np.array([num(T[(f'S{n}-Z', 'urand')][3]) for n in ns])
    cs = num(T[('Ap-Z', 'urand')][3]); cz = num(T[('Ap-Z', 'zero')][3])[0]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.0))
    a.fill_between(ns, U[:, 1], U[:, 2], color=PURPLE, alpha=0.12, lw=0)
    a.plot(ns, U[:, 0], 'o-', color=PURPLE, ms=5, label='random data (cap)')
    a.plot(ns, Z[:, 0], 'o--', color='#9a9a9a', ms=5, mfc='white', label='zero data (no cap)')
    a.plot([148], [0], 'D', color=INK2, ms=5)
    for n, u in zip(ns, U[:, 0]):
        if n < 112: a.text(n, u + 0.4, f'+{u:.1f} %', ha='center', fontsize=9, color=PURPLE)
        else: a.text(n + 3, u + 0.15, f'+{u:.1f} %', ha='left', fontsize=9, color=PURPLE)
    a.axhline(0, color=INK, lw=1)
    a.set_ylim(-1.5, 7); a.set_ylabel('faster than sequential (%)')
    a.legend(loc='upper right', fontsize=9)
    b.fill_between(ns, C[:, 1], C[:, 2], color=PURPLE, alpha=0.12, lw=0)
    b.plot(ns + [148], list(C[:, 0]) + [cs[0]], 'o-', color=PURPLE, ms=5)
    b.plot([148], [cs[0]], 'D', color=INK2, ms=5, zorder=3)
    for n, c in zip(ns + [148], list(C[:, 0]) + [cs[0]]):
        if n < 112: b.text(n, c + 12, f'{c:.0f}', ha='center', fontsize=9, color=PURPLE)
        else: b.text(n + 3, c + 4, f'{c:.0f}', ha='left', fontsize=9, color=PURPLE if n < 148 else INK2)
    b.axhline(cz, color=INK2, ls='--', lw=1); b.text(66, cz + 8, f'zero data: {cz:.0f} MHz', color=INK2, fontsize=9, va='bottom')
    b.set_ylim(1450, 1900); b.set_ylabel('MMA clock, random data (MHz)')
    for ax in (a, b):
        ax.set_xticks(ns + [148]); ax.set_xticklabels([str(n) for n in ns] + ['148\n(sequential)'])
        ax.set_xlim(56, 156); ax.set_xlabel('SMs that run MMA (the others run the L2 GEMV)')
    NUM['sweep_l2'] = dict(n=ns, urand=U[:, 0].tolist(), zero=Z[:, 0].tolist(), mma_clock=C[:, 0].tolist(), seq_clock=cs[0])
    fig.tight_layout(w_pad=3)
    save(fig, 'fig3_l2_sweep.png')


def fig4_l2_energy():
    """L2 GEMV only, random data. Each point = one split against the sequential schedule.
    The NVML energy counter is read once before and once after each ~1 s launch, so one launch's energy is noisy
    (about +-20-35 J sd between rounds on the same GPU; time is within ~2 ms). So we pool all launches of an arm
    (boards x rounds; 7 x 5 = 35 in job 25766) and compare means: x = T_seq / T_split - 1, y = E_split / E_seq - 1 (%).
    Bars = 95 % bootstrap interval (resampling launches of both arms, 4000 draws).
    Raw rows: set qgk, job 25766, read with analysis/schedule_shared_pools.load (LM_DATA)."""
    import sys, collections
    sys.path.insert(0, HERE)
    from schedule_shared_pools import load
    D = collections.defaultdict(list)
    boards = set()
    for r in load('qgk'):
        if r['arm'].endswith('-Z') and r['data'] == 'urand': D[r['arm']].append((r['energy_J'], r['total_ms'])); boards.add(r['gpu'])
    A = {a: np.array(v) for a, v in D.items()}
    ref = A['Ap-Z']; rng = np.random.default_rng(0)
    ns = [64, 80, 96, 112, 128]
    fig, ax = plt.subplots(figsize=(6.4, 4.3))
    out = {'boards': len(boards), 'n_launches': {a: len(v) for a, v in A.items()}, 'P_W': {a: float(v[:, 0].mean() / v[:, 1].mean() * 1e3) for a, v in A.items()},
           'mean_ms': {a: round(float(v[:, 1].mean()), 1) for a, v in A.items()}, 'mean_J': {a: round(float(v[:, 0].mean()), 1) for a, v in A.items()}}
    for n in ns:
        x = A[f'S{n}-Z']
        g = 100 * (ref[:, 1].mean() / x[:, 1].mean() - 1); e = 100 * (x[:, 0].mean() / ref[:, 0].mean() - 1)
        bs = []
        for _ in range(4000):
            i_ = rng.integers(0, len(x), len(x)); j_ = rng.integers(0, len(ref), len(ref))
            bs.append((100 * (ref[j_, 1].mean() / x[i_, 1].mean() - 1), 100 * (x[i_, 0].mean() / ref[j_, 0].mean() - 1)))
        bs = np.array(bs); gl, gh = np.percentile(bs[:, 0], [2.5, 97.5]); el, eh = np.percentile(bs[:, 1], [2.5, 97.5])
        ax.errorbar(g, e, xerr=[[g - gl], [gh - g]], yerr=[[e - el], [eh - e]], fmt='o', color=PURPLE, ecolor=PURPLE,
                    elinewidth=0.8, capsize=2, ms=6)
        dx, dy, ha = {80: (-0.12, 0.25, 'right')}.get(n, (0.12, 0.25, 'left'))
        ax.text(g + dx, e + dy, f'{n}', ha=ha, fontsize=9.5, color=PURPLE, fontweight='bold')
        out[n] = dict(faster_pct=round(g, 2), faster_ci=[round(gl, 2), round(gh, 2)], more_energy_pct=round(e, 2), energy_ci=[round(el, 2), round(eh, 2)])
    ax.plot([0], [0], 'D', color=INK2, ms=6)
    ax.text(0.15, -0.35, 'sequential', color=INK2, fontsize=9, va='top')
    ax.text(0.98, 0.04, 'labels: SMs that run MMA', transform=ax.transAxes, ha='right', fontsize=8.5, color=INK2)
    ax.axhline(0, color=INK, lw=0.8); ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlabel('faster than sequential (%)'); ax.set_ylabel('more energy than sequential (%)')
    ax.grid(True, axis='both'); ax.set_xlim(-0.5, 7); ax.set_ylim(-1.5, 8)
    NUM['energy_l2'] = out
    save(fig, 'fig4_l2_time_energy.png')


def fig2_l2_sweep_bars():
    """Keisuke: merge Fig 7 (sequential vs 96-SM colocated) and Fig 8 (sweep) into one bar figure with every split.
    Left: total time = no-cap time (zero data, grey) + extra time from the cap (random - zero, red). Right: MMA clock, random data."""
    arms = [(f'S{n}-Z', str(n)) for n in (64, 80, 96, 112, 128)] + [('Ap-Z', '148\n(sequential)')]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={'width_ratios': [1.2, 1]})
    seq_u = num(T[('Ap-Z', 'urand')][2])[0]
    for x, (arm, lab) in enumerate(arms):
        z = num(T[(arm, 'zero')][2]); u = num(T[(arm, 'urand')][2]); mc = num(T[(arm, 'urand')][3])
        last = arm == 'Ap-Z'
        a.bar(x, z[0], 0.66, color=NOCAP_C)
        a.bar(x, u[0] - z[0], 0.66, bottom=z[0], color=CAP_C)
        a.errorbar(x, u[0], yerr=[[u[0] - u[1]], [u[2] - u[0]]], fmt='none', ecolor=INK2, elinewidth=0.9, capsize=2)
        a.text(x, z[0] / 2, f'{z[0]:.0f}', ha='center', va='center', fontsize=9.5, color=INK)
        a.text(x, (z[0] + u[0]) / 2, f'+{u[0] - z[0]:.0f}', ha='center', va='center', fontsize=9.5, color='white', fontweight='bold')
        a.text(x, u[2] + 10, f'{u[0]:.0f} ms' if last else f'{u[0]:.0f} ms\n{100 * (1 - u[0] / seq_u):+.1f} %'.replace('+', '\u2212', 1) if u[0] > seq_u else f'{u[0]:.0f} ms', ha='center', va='bottom', fontsize=9, color=INK)
        b.bar(x, mc[0], 0.66, color=INK2 if last else PURPLE)
        b.errorbar(x, mc[0], yerr=[[mc[0] - mc[1]], [mc[2] - mc[0]]], fmt='none', ecolor=INK2, elinewidth=0.9, capsize=2)
        b.text(x, mc[2] + 8, f'{mc[0]:.0f}', ha='center', va='bottom', fontsize=9.5)
    for ax in (a, b):
        ax.set_xticks(range(len(arms))); ax.set_xticklabels([l for _, l in arms], fontsize=10); ax.set_xlim(-0.6, len(arms) - 0.4)
        ax.set_xlabel('SMs that run MMA (the others run the L2 GEMV)'); ax.set_axisbelow(True)
    a.set_ylim(0, 1180); a.set_ylabel('total time (ms)')
    from matplotlib.patches import Patch
    lg = a.legend(handles=[Patch(color=NOCAP_C, label='time without the cap (zero data)'),
                           Patch(color=CAP_C, label='extra time from the cap (random \u2212 zero data)')],
                  loc='lower left', fontsize=9.5, ncol=1, bbox_to_anchor=(0, 1.02), borderaxespad=0)
    zc = num(T[('Ap-Z', 'zero')][3])[0]
    b.axhline(zc, color=INK2, ls='--', lw=1); b.text(len(arms) - 0.45, zc + 8, f'zero data: {zc:.0f} MHz', color=INK2, fontsize=9, ha='right', va='bottom')
    b.set_ylim(1300, 1900); b.set_ylabel('MMA clock, random data (MHz)')
    fig.tight_layout(w_pad=1.5)
    save(fig, 'fig2_2_l2_coloc_sweep.png')

def fig_schematic():
    """doc Figure 6: the two schedules as blocks. Total times and MMA clocks: qgk medians (Ap-Z, S96-Z)."""
    from matplotlib.patches import Rectangle
    seq = dict(urand_ms=num(T[('Ap-Z', 'urand')][2])[0], mma_clock=num(T[('Ap-Z', 'urand')][3])[0])
    col = dict(urand_ms=num(T[('S96-Z', 'urand')][2])[0], mma_clock=num(T[('S96-Z', 'urand')][3])[0])
    MMA, L2 = '#EDB25A', '#A98BDB'
    fig, ax = plt.subplots(figsize=(10, 3.6)); ax.grid(False)
    H, GAP = 148, 70
    rows = [('Sequential', H + GAP, [(0, 600, 0, 148, MMA, f'MMA on 148 SMs\n{seq["mma_clock"]:.0f} MHz'), (600, seq['urand_ms'], 0, 148, L2, 'L2 GEMV on 148 SMs')], f'{seq["urand_ms"]:.0f} ms'),
            ('Colocated', 0, [(0, col['urand_ms'], 0, 96, MMA, f'MMA on 96 SMs, {col["mma_clock"]:.0f} MHz'), (0, col['urand_ms'], 96, 148, L2, 'L2 GEMV on the other 52 SMs')],
             f'{col["urand_ms"]:.0f} ms ({100 * (seq["urand_ms"] / col["urand_ms"] - 1):.1f} % sooner)')]
    for name, y0, blocks, lab in rows:
        for a, b, s0, s1, c, t in blocks:
            ax.add_patch(Rectangle((a, y0 + s0), b - a, s1 - s0, facecolor=c, edgecolor='white', lw=1.5))
            ax.text((a + b) / 2, y0 + (s0 + s1) / 2, t, color=INK, ha='center', va='center', fontsize=10, fontweight=600)
        ax.text(-15, y0 + H / 2, name, ha='right', va='center', fontsize=11, fontweight=600)
        ax.text(seq['urand_ms'] + 14, y0 + H / 2, lab, ha='left', va='center', fontsize=10.5, color=INK)
    ax.axvline(seq['urand_ms'], color=INK2, lw=0.8, ls=(0, (1, 2)))
    ax.set_xlim(0, 1300); ax.set_ylim(-5, 2 * H + GAP + 5); ax.set_yticks([]); ax.set_xlabel('time (ms), random data')
    ax.spines['left'].set_visible(False); ax.set_xticks([0, 200, 400, 600, 800, 1000])
    save(fig, 'fig0_coloc_schematic.png')


def derived():
    """The numbers of the case study that are computed from the qgk tables (medians over the boards)."""
    MW = {(r[0], r[1]): r for r in table('## qgk: clock and per-SM rate of each group')}
    G = {r[0]: r for r in table('## qgk: gain of the split')}   # median over boards of T_Ap / T_S - 1
    out = {}
    for n in ('64', '80', '96', '112', '128', 'p'):
        arm = f'S{n}-Z' if n != 'p' else 'Ap-Z'
        u, z = num(T[(arm, 'urand')][2])[0], num(T[(arm, 'zero')][2])[0]
        w, w0 = num(MW[(arm, 'urand')][3])[0], num(MW[('Ap-Z', 'urand')][3])[0]
        out[arm] = dict(urand_ms=u, zero_ms=z, cap_adds_ms=round(u - z, 1), mma_clock=num(T[(arm, 'urand')][3])[0],
                        gain_vs_seq_pct=num(G[arm][1])[0] if arm in G else 0.0,
                        mma_work_per_ms_per_sm_vs_seq_pct=round(100 * (w / w0 - 1), 1))
    NUM['derived'] = out
    nb = NUM.get('energy_l2', {}).get('boards')
    print(f'\nCase study (L2 GEMV, qgk medians over {nb or "the"} boards):')
    print('  arm     urand ms  zero ms  cap adds ms  gain (board median) %  MMA clock  MMA work/ms/SM vs seq %')
    for a, d in out.items():
        print(f'  {a:7s} {d["urand_ms"]:8.1f} {d["zero_ms"]:8.1f} {d["cap_adds_ms"]:12.1f} {d["gain_vs_seq_pct"]:+21.2f} {d["mma_clock"]:10.0f} {d["mma_work_per_ms_per_sm_vs_seq_pct"]:+24.1f}')
    if 'energy_l2' in NUM:
        e = NUM['energy_l2']
        print(f'\nPooled launches ({e["boards"]} boards, {e["n_launches"]["Ap-Z"]} launches per arm), random data: mean time, mean power, energy and speed-up against Ap-Z:')
        for a in ['Ap-Z'] + [f'S{n}-Z' for n in (64, 80, 96, 112, 128)]:
            n = int(a[1:-2]) if a != 'Ap-Z' else None
            extra = f'  faster {e[n]["faster_pct"]:+.2f} %  energy {e[n]["more_energy_pct"]:+.2f} %' if n else ''
            print(f'  {a:7s} {e["mean_ms"][a]:7.1f} ms  {e["P_W"][a]:6.1f} W  {e["mean_J"][a]:7.1f} J{extra}')


if __name__ == '__main__':
    if sys.argv[1:] == ['fig2_2']:
        fig2_l2_sweep_bars(); sys.exit(0)
    if sys.argv[1:] == ['fig2_1']:
        fig2_l2('fig2_1_l2_coloc.png'); sys.exit(0)
    fig1(); fig2(); fig2_l2(); fig3(); fig3_l2(); fig4_l2_energy(); fig2_l2_sweep_bars(); fig_schematic(); derived()
    json.dump(NUM, open(os.path.join(OUT, 'numbers_colocation.json'), 'w'), indent=1, default=float)
