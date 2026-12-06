"""The figures of the doc "The Missing Term in Speed of Light: Power Capping on Modern GPUs" (below: the doc), up to Observation 4,
and the numbers that the doc takes from them. Case study (colocation): doc_figs_colocation.py. The figure of each doc figure: results/doc_figs.md.
Output: results/fig/doc/ (figures, numbers_spike_gemv.json).

fig0   bf16 PFLOP/s by MMA spike length 20 / 50 / 100 / 500 ms, zero vs random data, against the data-sheet rate.
       fig0_kernel: with the pseudocode. fig0_2: bars only. fig0_3: bars only, peak labelled "data-sheet peak" (doc Figure 1).
fig1   SM clock during a 100 ms spike: the two steps. fig1_2: with the 150 ms after it.
       fig1_3: the same, with the big step at its measured median time (doc Figure 2).
fig2   SM clock during and after 20 / 50 / 100 ms spikes; time to 95 % of the max clock. fig2_1 (default), fig2_3 (panels),
       fig2_4 (strips), fig2_5 (strips with a label on each curve, doc Figure 3).
fig4   SM clock during a 500 ms spike by the number of SMs that run MMA. fig4_1: with the 500 ms after it (doc Figure 4).
fig5   HBM GEMV for 1000 ms from idle: the TMA kernel (7.4 TB/s) vs the plain-load kernel (4.6 TB/s), SM clock.
fig7, fig8  HBM / L2 GEMV after a 100 ms spike, zero vs random data: SM clock (left), GEMV throughput (right).
fig9   SM clock after the MMA spike: zero-data MMA spike, HBM GEMV, L2 GEMV on one plot.
fig10* the HBM and L2 GEMV after a spike. fig10_3: clock and throughput relative to the zero-data run; fig10_4: also 50 ms of idle;
       fig10_5: fig10_3 with marks and no right axis; fig10_6: SM clock (MHz) and GEMV throughput (TB/s) on two axes (doc Figure 5).
sm_share  MMA throughput of n SMs against 148 SMs under the cap ("112 SMs deliver about 85 %"), from the cap-loss table of
          results/mma_per_cycle_by_sm_count.md (set k). For your own data, write that table with mma_per_cycle_by_sm_count.py
          and set MMA_PER_CYCLE_MD=<file>.

"Max clock" in the recovery numbers is 1965 MHz (idle). "To 95 %" = the median clock stays at or above 0.95 x 1965 MHz;
"to 1950" = it stays at or above 1950 MHz (the "back to max" of results/blog_figs.md).
Data: sets t2, l1, wa, gv2_smoke, gv10, gv10u. The jobs come from lmdata.JOBS; for your own jobs set JOB_<SET>
(a comma-separated list pools several jobs). The original l1 and wa jobs are in a second data dir, so LM_DATA lists both.
Run: cd analysis && LM_DATA=<dir>[:<dir>] python doc_figs.py   (Inter font if installed; else the matplotlib default)
Every clock trace is the median over runs of the all-SM clock (0.1 ms bins); every rate is the median over runs.
The script writes over the figures in results/fig/doc/. On your own data, copy the repository first or compare with git diff."""
import os, re, sys, json, collections
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lmdata import load, job, burst_event   # noqa

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'fig', 'doc')
os.makedirs(OUT, exist_ok=True)
INK, INK2, GRID = '#111111', '#666666', '#e6e6e6'
BLUE, PURPLE, RED, GREY = '#2a78d6', '#5600b3', '#e04a4a', '#9a9a9a'
HBM_C, L2_C, OLD_C, ZERO_C = BLUE, PURPLE, RED, GREY
plt.rcParams.update({'font.family': 'Inter', 'font.size': 11, 'figure.facecolor': 'white', 'axes.facecolor': 'white',
                     'savefig.facecolor': 'white', 'axes.edgecolor': '#bbbbbb', 'axes.labelcolor': '#444444',
                     'xtick.color': INK2, 'ytick.color': INK2, 'axes.grid': True, 'axes.grid.axis': 'y', 'grid.color': GRID,
                     'grid.linewidth': 0.8, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.spines.left': False,
                     'ytick.left': False, 'lines.linewidth': 2, 'legend.frameon': False, 'text.color': INK})
SM, FLOP_CYC, PRE, MAXC = 148, 8192, 50, 1965.0   # MAXC: the idle SM clock (MHz)
R95 = 0.95 * MAXC
NUM = {}


def save(fig, name):
    p = os.path.join(OUT, name); fig.savefig(p, dpi=200, bbox_inches='tight', pad_inches=0.15); plt.close(fig); print(p)


def med_rows(rs, t0=PRE):
    L = min(r['tr'].shape[2] for r in rs); X = np.stack([r['tr'][8, 0, :L] for r in rs]).astype(float); X[X <= 0] = np.nan
    return rs[0]['t'][:L] - t0, np.nanmedian(X, 0)


def first_stay(t, x, start, thr):
    """ms after `start` from which the clock stays >= thr until the record ends (empty bins do not count)."""
    k = np.where((t >= start) & (x < thr))[0]
    return float(t[k[-1] + 1] - start) if len(k) else 0.0


def timeline(top, items, title='active'):
    """Activity rows drawn as double arrows from a to b (ms), label at the right end."""
    for i, (a, b, c, lab) in enumerate(items):
        y = len(items) - 1 - i
        top.annotate('', xy=(a, y), xytext=(b, y), arrowprops=dict(arrowstyle='<|-|>', color=c, lw=1.6, shrinkA=0, shrinkB=0, mutation_scale=9))
        top.text(b + 4, y, lab, color=c, va='center', ha='left', fontsize=9.5)
    top.set_yticks([]); top.grid(False); top.spines['bottom'].set_visible(False); top.tick_params(axis='x', length=0)
    top.set_ylim(-0.7, len(items) - 0.3)
    if title: top.set_title(title, loc='left', fontsize=9.5, color=INK2, pad=2)


def two_axes(h=4.8, w=9):
    return plt.subplots(2, 1, figsize=(w, h), sharex=True, gridspec_kw=dict(height_ratios=[1, 4.2], hspace=0.05))


def groups(rows, key=lambda r: (r['cfg']['name'], r['cfg']['X'], int(r['cfg']['B']), r['data'])):
    G = collections.defaultdict(list)
    for r in rows: G[key(r)].append(r)
    return G


# ---------------- data
T2 = [r for r in load('t2') if r['name'] == 't2a' and r['nA'] == SM]
LONG = [r for r in load('l1') + load('wa') if r['name'] in ('l1', 'w4') and r['cfg'].get('pat') == 'G50,H500,G500']
G2 = groups(load('gv2_smoke'))   # jobs: lmdata.JOBS or JOB_GV2_SMOKE / JOB_GV10 / JOB_GV10U (comma-separated lists are pooled)
G10 = groups(load('gv10'))
GU = groups(load('gv10u'))
t2rows = lambda T, d='urand': [r for r in T2 if int(r['cfg']['T']) == T and r['data'] == d]


# ---------------- fig 0: the kernel, and PFLOP/s by MMA spike length
CODE = r"""# the MMA spike, on all 148 SMs at the same time

A, B = bf16 tiles, random data (or all zeros)   # loaded once
C = 0

for T ms:             # T = 20, 50, 100 or 500
    C += A @ B        # tensor-core matrix multiply

# A, B never change: no memory traffic,
# only the tensor cores do work
# at the same time: record the SM clock every 50 us"""


def fig0(with_code=True, name=None, peak_label=None):   # with_code=False: bars only, for the post. fig0_3: label 'data-sheet peak'
    peak = SM * FLOP_CYC * 1852e6 * 1e-12             # 2245 TFLOP/s: the spec dense bf16 rate
    Ts = [20, 50, 100, 500]
    rows = lambda T, d: t2rows(T, d) if T != 500 else [r for r in LONG if r['nA'] == SM and r['data'] == d]
    val = {d: [float(np.median([burst_event(r)['tf'] for r in rows(T, d)])) for T in Ts] for d in ('zero', 'urand')}
    NUM['fig0'] = dict(peak=peak, T=Ts, zero=val['zero'], urand=val['urand'], runs=[len(rows(T, 'urand')) for T in Ts])
    if with_code:
        fig = plt.figure(figsize=(12, 3.8))
        ax = fig.add_axes([0.0, 0.0, 0.52, 1.0]); ax.axis('off')
        ax.add_patch(plt.Rectangle((0.01, 0.03), 0.98, 0.94, transform=ax.transAxes, color='#f6f6f6', lw=0))
        ax.text(0.04, 0.90, CODE, family='monospace', fontsize=9.6, va='top', ha='left', color=INK, transform=ax.transAxes, linespacing=1.45)
        bx = fig.add_axes([0.60, 0.17, 0.38, 0.74])
    else:
        fig = plt.figure(figsize=(6.4, 4.2))
        bx = fig.add_axes([0.13, 0.15, 0.83, 0.74])
    x = np.arange(len(Ts)); w = 0.36
    bx.set_axisbelow(True)   # grid lines behind the bars
    bx.bar(x - w / 2, [v / 1000 for v in val['zero']], w, color='#cfcfcf', label='zero data')
    bb = bx.bar(x + w / 2, [v / 1000 for v in val['urand']], w, color=BLUE, label='random data')
    bx.axhline(peak / 1000, color=INK2, lw=1, ls=(0, (4, 3)))
    bx.text(len(Ts) - 0.5, peak / 1000 + 0.03, peak_label or f'spec {peak / 1000:.2f}', color=INK2, ha='right', va='bottom', fontsize=9)
    for i, v in enumerate(val['urand']):
        bx.text(x[i] + w / 2, v / 1000 - 0.05, f'{v / 1000:.2f}', ha='center', va='top', fontsize=9, color='white', fontweight='bold')
        bx.text(x[i] + w / 2, v / 1000 - 0.20, f'-{100 * (1 - v / peak):.0f}%', ha='center', va='top', fontsize=8.5, color='white')
    bx.set_xticks(x); bx.set_xticklabels([f'{T} ms' for T in Ts]); bx.set_xlabel('MMA spike length')
    bx.set_ylim(0, 2.6); bx.set_ylabel('bf16 PFLOP/s (mean over the MMA spike)')
    bx.legend(loc='lower left', fontsize=9, ncol=2, bbox_to_anchor=(0, 1.0))
    p = os.path.join(OUT, name or ('fig0_kernel.png' if with_code else 'fig0_2_throughput.png'))
    fig.savefig(p, dpi=200); plt.close(fig); print(p)


# ---------------- fig 1: the clock during a 100 ms burst (as v4)
def fig1(with_recovery=False):
    """fig1: the clock during one 100 ms MMA spike. fig1_1 (with_recovery): the same, plus the 150 ms after it (idle GPU)."""
    t, z = med_rows(t2rows(100, 'zero')); _, u = med_rows(t2rows(100))
    xmax = 250 if with_recovery else 100
    m = (t >= -2) & (t <= xmax)
    plat = np.nanmedian(u[(t >= 2) & (t < 38)]); late = np.nanmedian(u[(t >= 90) & (t < 100)]); dip = np.nanmin(u[(t >= 0) & (t < 2)])
    zlev = np.nanmedian(z[(t >= 2) & (t < 100)])
    NUM['fig1'] = dict(plateau=plat, late_90_100=late, dip_min=dip, zero_level=zlev)
    fig, ax = plt.subplots(figsize=(10 if with_recovery else 8, 3.8))
    ax.plot(t[m], z[m], color=ZERO_C, lw=1.5, ls=(0, (4, 2)))
    ax.plot(t[m], u[m], color=BLUE, lw=1.9)
    ax.text(99, zlev + (-8 if with_recovery else 12), 'zero data (no cap)', color=INK2, ha='right', va='top' if with_recovery else 'bottom', fontsize=10)
    ax.text(99, late - 12, 'random data', color=BLUE, ha='right', va='top', fontsize=10)
    ax.annotate('', xy=(2, 1925), xytext=(38, 1925), arrowprops=dict(arrowstyle='<->', color=INK2, lw=1))
    ax.text(20, 1932, f'first step down\n~{100 * (1 - plat / zlev):.0f} % below', ha='center', va='bottom', fontsize=9.5)
    ax.annotate('', xy=(40, 1925), xytext=(100, 1925), arrowprops=dict(arrowstyle='<->', color=INK2, lw=1))
    ax.text(70, 1932, f'second step down\n~{100 * (1 - late / zlev):.0f} % below by 100 ms', ha='center', va='bottom', fontsize=9.5)
    ax.axvline(40, ymax=0.93 if with_recovery else 1, color=INK2, lw=0.8, ls=(0, (1, 2)))
    ax.annotate('start dip', xy=(0.6, dip + 10), xytext=(8, 1560), fontsize=9.5, color=INK2, arrowprops=dict(arrowstyle='->', color=INK2, lw=0.8))
    if with_recovery:
        r95 = first_stay(t, u, 100, R95); rmax = first_stay(t, u, 100, 1950)
        NUM['fig1_1'] = dict(to_95pct_after_end_ms=r95, to_1950_after_end_ms=rmax)
        ax.axvspan(0, 100, color='#000000', alpha=0.05, lw=0, zorder=0)
        ax.plot([100, 250], [R95, R95], color=INK2, lw=0.8, ls=(0, (1, 2)))
        ax.text(248, R95 - 6, '95 % of max clock', color=INK2, ha='right', va='top', fontsize=8.5)
        ax.axvline(100 + r95, ymax=0.93, color=BLUE, lw=0.9, ls=(0, (3, 3)), alpha=0.6)
        ax.annotate('', xy=(100, 1600), xytext=(100 + r95, 1600), arrowprops=dict(arrowstyle='<|-|>', color=BLUE, lw=0.9, shrinkA=0, shrinkB=0, mutation_scale=7))
        ax.text(100 + r95 / 2, 1608, f'{r95:.0f} ms', color=BLUE, ha='center', va='bottom', fontsize=9)
        # name the regions in the figure itself: grey = MMA spike, white = idle
        # region headers along the top: small semibold caps, centred in each region, clear of the start-dip arrow
        hdr = dict(color='#333333', ha='center', va='top', fontsize=9.5, fontweight=600)
        ax.text(50, 2052, 'MMA SPIKE', **hdr)
        ax.text(175, 2052, 'IDLE', **hdr)
    ax.set_xlim(-2, xmax + 1); ax.set_ylim(1480, 2060 if with_recovery else 2010)
    ax.set_xlabel('time since the MMA spike started (ms)'); ax.set_ylabel('SM clock (MHz)')
    save(fig, 'fig1_2_two_stages_recovery.png' if with_recovery else 'fig1_two_stages.png')   # fig1_1 = original


def fig1_step():
    """fig1_3: doc Figure 2 (fig1_2) with the big step measured, not drawn at a fixed 40 ms.
    Step time per run: the first-step rule of limits_single_burst.steps (clock >= 20 MHz below its 10-40 ms level for 10 ms).
    Line: median over runs. Band: 25th-75th percentile over runs."""
    from limits_single_burst import steps
    R = t2rows(100)
    st = np.array([steps(r, PRE, PRE + 100)[0] for r in R])
    med, q1, q3 = np.nanmedian(st), *np.nanpercentile(st, [25, 75])
    t, z = med_rows(t2rows(100, 'zero')); _, u = med_rows(R)
    m = (t >= -2) & (t <= 250)
    plat = np.nanmedian(u[(t >= 2) & (t < 34)]); late = np.nanmedian(u[(t >= 90) & (t < 100)]); dip = np.nanmin(u[(t >= 0) & (t < 2)])
    zlev = np.nanmedian(z[(t >= 2) & (t < 100)])
    r95 = first_stay(t, u, 100, R95)
    NUM['fig1_3'] = dict(runs=len(R), step_ms_per_run=sorted(np.round(st, 1).tolist()), step_median_ms=med, step_q25_ms=q1, step_q75_ms=q3,
                         to_95pct_after_end_ms=r95)
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.axvspan(0, 100, color='#000000', alpha=0.05, lw=0, zorder=0)
    ax.axvline(med, ymax=0.86, color=INK2, lw=0.8, ls=(0, (1, 2)), zorder=1)
    ax.plot(t[m], z[m], color=ZERO_C, lw=1.5, ls=(0, (4, 2)))
    ax.plot(t[m], u[m], color=BLUE, lw=1.9)
    ax.text(99, zlev - 8, 'zero data (no cap)', color=INK2, ha='right', va='top', fontsize=10)
    ax.text(99, late - 12, 'random data', color=BLUE, ha='right', va='top', fontsize=10)
    ax.annotate('', xy=(2, 1925), xytext=(med - 1, 1925), arrowprops=dict(arrowstyle='<->', color=INK2, lw=1))
    ax.text((2 + med) / 2, 1932, f'first step down\n~{100 * (1 - plat / zlev):.0f} % below', ha='center', va='bottom', fontsize=9.5)
    ax.annotate('', xy=(med + 1, 1925), xytext=(100, 1925), arrowprops=dict(arrowstyle='<->', color=INK2, lw=1))
    ax.text((med + 100) / 2, 1932, f'second step down\n~{100 * (1 - late / zlev):.0f} % below by 100 ms', ha='center', va='bottom', fontsize=9.5)
    ax.annotate('start dip', xy=(0.6, dip + 10), xytext=(8, 1560), fontsize=9.5, color=INK2, arrowprops=dict(arrowstyle='->', color=INK2, lw=0.8))
    ax.plot([100, 250], [R95, R95], color=INK2, lw=0.8, ls=(0, (1, 2)))
    ax.text(248, R95 - 6, '95 % of max clock', color=INK2, ha='right', va='top', fontsize=8.5)
    ax.axvline(100 + r95, ymax=0.93, color=BLUE, lw=0.9, ls=(0, (3, 3)), alpha=0.6)
    ax.annotate('', xy=(100, 1600), xytext=(100 + r95, 1600), arrowprops=dict(arrowstyle='<|-|>', color=BLUE, lw=0.9, shrinkA=0, shrinkB=0, mutation_scale=7))
    ax.text(100 + r95 / 2, 1608, f'{r95:.0f} ms', color=BLUE, ha='center', va='bottom', fontsize=9)
    hdr = dict(color='#333333', ha='center', va='top', fontsize=9.5, fontweight=600)
    ax.text(50, 2052, 'MMA SPIKE', **hdr); ax.text(175, 2052, 'IDLE', **hdr)
    ax.set_xlim(-2, 251); ax.set_ylim(1480, 2060)
    ax.set_xticks([0, round(med), 50, 100, 150, 200, 250])
    ax.set_xlabel('time since the MMA spike started (ms)'); ax.set_ylabel('SM clock (MHz)')
    save(fig, 'fig1_3_two_stages_step.png')


# ---------------- fig 2: during and after bursts of 20 / 50 / 100 ms
BURSTS = [(20, '#E69F00'), (50, BLUE), (100, PURPLE)]


def fig2(shaded=False):
    """fig2_recovery = original (black 20 ms line). fig2_1 (default): original layout, timeline arrows above, orange 20 ms line.
    fig2_2 (shaded=True): spikes shaded as in Fig 2, three stacked grey bands, no timeline panel."""
    NUM['fig2'] = {}
    if shaded:
        fig, ax = plt.subplots(figsize=(9, 4.4))
        for i, (T, c) in enumerate(BURSTS):
            ax.axvspan(0, T, color='#000000', alpha=0.045, lw=0, zorder=0)
            ax.text(T - 1.5, 2038, f'{T} ms spike', color=c, ha='right', va='top', fontsize=9, fontweight='bold')
        ax.text(178, 2038, 'idle', color=INK2, ha='center', va='top', fontsize=9, fontweight='bold')
    else:
        fig, (top, ax) = two_axes(5.2)
        timeline(top, [(0, T, c, f'{T} ms MMA spike') for T, c in BURSTS], title='MMA spike length')
    t, z = med_rows(t2rows(100, 'zero')); m = (t >= -2) & (t <= 250)
    ax.plot(t[m], z[m], color=ZERO_C, lw=1.4, ls=(0, (4, 2)))
    ax.text(60, 1846, 'zero data (no cap)', color=INK2, ha='center', va='top', fontsize=9)
    ax.axhline(R95, color=INK2, lw=0.8, ls=(0, (1, 2)))
    ax.text(252, R95 + 4, '95 % of max clock', color=INK2, ha='right', va='bottom', fontsize=8.5)
    for i, (T, c) in enumerate(BURSTS):
        t, u = med_rows(t2rows(T)); m = (t >= -2) & (t <= T + 150)
        ax.plot(t[m], u[m], color=c, lw=1.6)
        ax.axvline(T, color=c, lw=0.8, ls=(0, (2, 2)))
        r95 = first_stay(t, u, T, R95); rmax = first_stay(t, u, T, 1950)
        y = 1505 + 30 * (len(BURSTS) - 1 - i)
        if r95 >= 1:
            ax.annotate('', xy=(T, y), xytext=(T + r95, y), arrowprops=dict(arrowstyle='<|-|>', color=c, lw=1.2, shrinkA=0, shrinkB=0, mutation_scale=7))
            ax.text(T + r95 + 2, y, f'{r95:.0f} ms to 95 %', color=c, va='center', ha='left', fontsize=9)
            if T == 100:   # mark where the 100 ms spike's clock is back to 95 % (as in figs 7 and 8)
                ax.axvline(T + r95, color=c, lw=0.9, ls=(0, (3, 3)), alpha=0.6, zorder=1)
        else:
            ax.text(T + 2, y, '< 1 ms to 95 %', color=c, va='center', ha='left', fontsize=9)
        NUM['fig2'][T] = dict(runs=len(t2rows(T)), to_95pct_after_end_ms=r95, to_1950_after_end_ms=rmax,
                              clock_last_2ms=float(np.nanmedian(u[(t >= T - 2) & (t < T)])))
    ax.set_xlim(-3, 255); ax.set_ylim(1480, 2045 if shaded else 2000)
    ax.set_xlabel('time since the MMA spike started (ms)'); ax.set_ylabel('SM clock (MHz)')
    save(fig, 'fig2_2_recovery_shaded.png' if shaded else 'fig2_1_recovery.png')


def fig2_alt(mode):
    """Fig 3 proposals without overlapping shades. mode='panels' -> fig2_3: one panel per spike length, each shaded as in Fig 2.
    mode='strips' -> fig2_4: one plot; each spike is a coloured bar in its own row along the top (no overlap)."""
    t0, z = med_rows(t2rows(100, 'zero')); mz = (t0 >= -2) & (t0 <= 250)
    curves = []
    for T, c in BURSTS:
        t, u = med_rows(t2rows(T)); curves.append((T, c, t, u, first_stay(t, u, T, R95)))

    def recov(ax, T, c, r95, y):
        if r95 >= 1:
            ax.annotate('', xy=(T, y), xytext=(T + r95, y), arrowprops=dict(arrowstyle='<|-|>', color=c, lw=1.2, shrinkA=0, shrinkB=0, mutation_scale=7))
            ax.text(T + r95 + 2, y, f'{r95:.0f} ms to 95 %', color=c, va='center', ha='left', fontsize=9)
        else:
            ax.text(T + 2, y, '< 1 ms to 95 %', color=c, va='center', ha='left', fontsize=9)

    if mode == 'panels':
        fig, axs = plt.subplots(3, 1, figsize=(9, 7.6), sharex=True, sharey=True, gridspec_kw=dict(hspace=0.28))
        for ax, (T, c, t, u, r95) in zip(axs, curves):
            ax.axvspan(0, T, color='#000000', alpha=0.05, lw=0, zorder=0)
            ax.plot(t0[mz], z[mz], color=ZERO_C, lw=1.3, ls=(0, (4, 2)))
            ax.axhline(R95, color=INK2, lw=0.8, ls=(0, (1, 2)))
            m = (t >= -2) & (t <= T + 150); ax.plot(t[m], u[m], color=c, lw=1.7)
            recov(ax, T, c, r95, 1530)
            ax.set_title(f'{T} ms MMA spike (shaded)', loc='left', color=c, fontsize=10.5, fontweight=600, pad=4)
            ax.set_ylim(1480, 2000); ax.set_ylabel('SM clock (MHz)', fontsize=9.5)
        axs[0].text(T + 140, R95 + 4, '95 % of max clock', color=INK2, ha='right', va='bottom', fontsize=8.5)
        axs[0].text(60, 1846, 'zero data (no cap)', color=INK2, ha='center', va='top', fontsize=9)
        axs[-1].set_xlim(-3, 255); axs[-1].set_xlabel('time since the MMA spike started (ms)')
        save(fig, 'fig2_3_recovery_panels.png')
    else:
        # mode='labeled' -> fig2_5 (doc Figure 3 proposal): the strips layout without the zero-data line, and a label on each curve.
        # fig2_4_recovery_strips.png stays the original.
        labeled = mode == 'labeled'
        fig, ax = plt.subplots(figsize=(9, 4.8))
        if not labeled:
            ax.plot(t0[mz], z[mz], color=ZERO_C, lw=1.4, ls=(0, (4, 2)))
            ax.text(60, 1846, 'zero data (no cap)', color=INK2, ha='center', va='top', fontsize=9)
        ax.axhline(R95, color=INK2, lw=0.8, ls=(0, (1, 2)))
        ax.text(252, R95 + 4, '95 % of max clock', color=INK2, ha='right', va='bottom', fontsize=8.5)
        for i, (T, c, t, u, r95) in enumerate(curves):
            yc = 2080 - 24 * i   # one row per spike above the 2000 MHz line
            ax.fill_between([0, T], yc - 8, yc + 8, color=c, alpha=0.30, lw=0)
            ax.text(T + 3, yc, f'{T} ms MMA spike', color=c, va='center', ha='left', fontsize=9.5)
            ax.axvline(T, ymax=(2028 - 1480) / (2095 - 1480), color=c, lw=0.8, ls=(0, (2, 2)))
            m = (t >= -2) & (t <= T + 150); ax.plot(t[m], u[m], color=c, lw=1.6)
            recov(ax, T, c, r95, 1505 + 30 * (len(BURSTS) - 1 - i))
            if labeled:   # label each curve in an empty spot next to it (placed by hand for the t2 medians)
                x, y, ha, va = {20: (60, 1972, 'center', 'bottom'), 50: (68, 1690, 'center', 'top'), 100: (139, 1718, 'left', 'center')}[T]
                ax.text(x, y, f'{T} ms spike', color=c, ha=ha, va=va, fontsize=10, fontweight='bold')
        ax.set_yticks(range(1500, 2001, 100)); ax.set_ylim(1480, 2095); ax.set_xlim(-3, 255)
        ax.set_xlabel('time since the MMA spike started (ms)'); ax.set_ylabel('SM clock (MHz)')
        name = 'fig2_5_recovery_labeled.png' if labeled else 'fig2_4_recovery_strips.png'
        save(fig, name)


# ---------------- fig 4 / 4.1: a 500 ms burst by the number of MMA SMs (4.1 adds the 500 ms after it)
SMS = [(96, '#E69F00'), (104, '#009E73'), (120, '#56B4E9'), (136, '#0072B2'), (148, PURPLE)]   # Okabe-Ito hues (colour-blind safe) + the site purple


def fig4(with_recovery=False):
    key = 'fig4_1' if with_recovery else 'fig4'; NUM[key] = {}
    xmax = 1000 if with_recovery else 500
    if with_recovery:
        fig, (top, ax) = two_axes(5.0, 9.5); timeline(top, [(0, 500, INK, '500 ms MMA spike')], title=None)
    else:
        fig, ax = plt.subplots(figsize=(9, 4.0))
    t, z = med_rows([r for r in LONG if r['nA'] == 148 and r['data'] == 'zero']); m = (t >= -5) & (t <= xmax)
    ax.plot(t[m], z[m], color=ZERO_C, lw=1.4, ls=(0, (4, 2)))
    for n, c in SMS:
        rs = [r for r in LONG if r['nA'] == n and r['data'] == 'urand']
        t, u = med_rows(rs); m = (t >= -5) & (t <= xmax)
        late = float(np.nanmedian(u[(t >= 420) & (t < 480)]))
        r95 = first_stay(t, u, 500, R95); rmax = first_stay(t, u, 500, 1950)
        NUM[key][n] = dict(runs=len(rs), clock_420_480=late, to_95pct_after_end_ms=r95, to_1950_after_end_ms=rmax)
        lab = (f'{n} SMs: {r95:.0f} ms to 95 %' if r95 >= 1 else f'{n} SMs: < 1 ms to 95 %') if with_recovery else None
        ax.plot(t[m], u[m], color=c, lw=1.5, label=lab)
        if not with_recovery: ax.text(503, late, f'{n} SMs', color=c, va='center', fontsize=9.5)
    if with_recovery:
        ax.axvline(500, color=INK2, lw=0.8, ls=(0, (1, 2)))
        ax.axhline(R95, color=INK2, lw=0.8, ls=(0, (1, 2)))
        ax.text(995, R95 + 4, '95 % of max clock', color=INK2, ha='right', va='bottom', fontsize=8.5)
        ax.text(10, 1874, 'zero data, 148 SMs (no cap)', color=INK2, ha='left', va='bottom', fontsize=9)
        ax.legend(loc='lower right', fontsize=9, title='random data; after the MMA spike ends:', title_fontsize=9,
                  frameon=True, facecolor='white', edgecolor='none', framealpha=1)
        ax.set_xlim(-5, 1005)
    else:
        ax.text(498, float(np.nanmedian(z[(t >= 10) & (t < 500)])) + 6, 'zero data, 148 SMs (no cap)', color=INK2, ha='right', va='bottom', fontsize=9)
        ax.set_xlim(-5, 540)
    ax.set_ylim(1480, 2000)
    ax.set_xlabel('time since the MMA spike started (ms)'); ax.set_ylabel('SM clock (MHz)')
    save(fig, 'fig4_1_sm_count_recovery.png' if with_recovery else 'fig4_sm_count.png')


# ---------------- fig 5: HBM GEMV for 1000 ms from idle, TMA kernel vs old kernel
def fig5():
    fig, ax = plt.subplots(figsize=(9, 4.0)); NUM['fig5'] = {}
    for G, x, c, lab in ((G2, 'Y', HBM_C, 'HBM GEMV'), (GU, 'U', OLD_C, 'old HBM GEMV')):
        rs = G[('gvl', x, 0, 'urand')]; t, u = med_rows(rs); m = (t >= -20) & (t <= 1200)
        rate = float(np.median([r['ph_light'][1] * 1e-12 for r in rs]))
        drop = float(t[(t > 20) & (t < 1000) & (u < 1950)][0]) if np.any((t > 20) & (t < 1000) & (u < 1950)) else None
        NUM['fig5'][lab] = dict(runs=len(rs), TBps=rate, clock_900_1000=float(np.nanmedian(u[(t >= 900) & (t < 1000)])),
                               below_1950_from_ms=drop, back_to_1950_after_end_ms=first_stay(t, u, 1000, 1950))
        ax.plot(t[m], u[m], color=c, lw=1.8)
        yl = float(np.nanmedian(u[(t >= 900) & (t < 1000)]))
        ax.text(985, yl + (-30 if x == 'Y' else 10), f'{lab}, {rate:.1f} TB/s', color=c, ha='right', va='top' if x == 'Y' else 'bottom', fontsize=10)
    ax.axvline(1000, color=INK2, lw=0.8, ls=(0, (1, 2)))
    ax.text(1006, 1700, 'GEMV\nstops', color=INK2, ha='left', va='center', fontsize=9)
    ax.set_xlim(-20, 1200); ax.set_ylim(1680, 2000)
    ax.set_xlabel('time since the GEMV started, from idle (ms)'); ax.set_ylabel('SM clock (MHz)')
    save(fig, 'fig5_hbm_from_idle_1000ms.png')


# ---------------- fig 7 / 8: after a 100 ms burst, zero vs random data: SM clock (left) and GEMV throughput (right)
SPAN = 3.0


def windows(rs):
    r0 = rs[0]; ph = [i for i, b in enumerate(r0['ph_light']) if b > 0]
    a = np.array([r0['ph_start_ms'][i] for i in ph]) - PRE; b = np.array([r0['ph_end_ms'][i] for i in ph]) - PRE
    rate = np.median([[r['ph_light'][i] / ((r['ph_end_ms'][i] - r['ph_start_ms'][i]) * 1e-3) * 1e-12 for i in ph] for r in rs], 0)
    return a, b, rate


def fig_clock_tput(x, c, lab, name, show_lost):
    u, z = G10[('gv10', x, 100, 'urand')], G10[('gv10', x, 100, 'zero')]
    fig, (ac, at) = plt.subplots(1, 2, figsize=(12, 4.0), gridspec_kw=dict(wspace=0.22))
    t, cu = med_rows(u); _, cz = med_rows(z); m = (t >= -5) & (t <= 320)
    ac.plot(t[m], cz[m], color=ZERO_C, lw=1.5, ls=(0, (4, 2)), label='zero-data MMA spike')
    ac.plot(t[m], cu[m], color=c, lw=1.8, label='random-data MMA spike')
    for e in (100, 300): ac.axvline(e, color=INK2, lw=0.8, ls=(0, (1, 2)))
    ac.text(50, 1985, 'MMA spike', color=INK2, ha='center', va='bottom', fontsize=9.5)
    ac.text(200, 1985, lab, color=c, ha='center', va='bottom', fontsize=9.5)
    ac.set_xlim(-5, 320); ac.set_ylim(1480, 2020)
    ac.set_xlabel('time since the MMA spike started (ms)'); ac.set_ylabel('SM clock (MHz)')
    ac.legend(loc='lower right', fontsize=9.5)
    trec = 100 + first_stay(t, cu, 100, R95)   # the clock stays >= 95 % of max from here
    ac.axvline(trec, ymax=0.9, color=c, lw=0.9, ls=(0, (3, 3)), alpha=0.6, zorder=1)
    at.axvline(trec, color=c, lw=0.9, ls=(0, (3, 3)), alpha=0.6, zorder=1)
    ac.text(trec + 2, 1745, '95 % clock', color=c, alpha=0.8, ha='left', va='bottom', fontsize=8.5)
    ac.annotate('', xy=(100, 1640), xytext=(trec, 1640), arrowprops=dict(arrowstyle='<|-|>', color=c, lw=0.9, alpha=0.7, shrinkA=0, shrinkB=0, mutation_scale=7))
    ac.text((100 + trec) / 2, 1648, f'{trec - 100:.0f} ms', color=c, alpha=0.9, ha='center', va='bottom', fontsize=8.5)
    ac.axvspan(0, 100, color='#000000', alpha=0.05, lw=0, zorder=0)
    a, b, ru = windows(u); _, _, rz = windows(z)
    lost = float(np.sum((rz - ru) * (b - a) * 1e-3)); extra = lost / float(np.mean(rz)) * 1e3
    xs = np.c_[a, b].ravel(); yu, yz = np.repeat(ru, 2), np.repeat(rz, 2)
    at.fill_between(xs, yu, yz, color=c, alpha=0.15, lw=0)
    at.plot(xs, yz, color=ZERO_C, lw=1.6, ls=(0, (4, 2)), label='zero-data MMA spike')
    at.plot(xs, yu, color=c, lw=2.0, label='random-data MMA spike')
    top_y = round(float(rz.max()) + 0.3, 1)
    if show_lost:
        at.text(104, float(ru[0]) - 0.15, f'+{extra:.1f} ms to finish the same work', color=INK2, ha='left', va='top', fontsize=9.5)
    at.set_xlim(95, 305); at.set_ylim(top_y - SPAN, top_y)
    at.set_xlabel('time since the MMA spike started (ms)'); at.set_ylabel(f'{lab} throughput (TB/s)')
    at.legend(loc='lower right', fontsize=9.5)
    NUM[name] = dict(runs=(len(u), len(z)), rate_urand_TBps=[float(v) for v in ru], rate_zero_TBps=[float(v) for v in rz],
                     lost_GB=lost * 1e3, extra_ms=extra, first10_loss=float(1 - ru[0] / rz[0]), clock_95pct_after_spike_ms=trec - 100,
                     clock_100_110_urand=float(np.nanmedian(cu[(t >= 100) & (t < 110)])), clock_100_110_zero=float(np.nanmedian(cz[(t >= 100) & (t < 110)])))
    save(fig, name)


# ---------------- fig 9: SM clock after the MMA spike: zero data, HBM GEMV, L2 GEMV
def fig9():
    fig, (top, ax) = two_axes(5.0)
    timeline(top, [(0, 100, INK, 'MMA spike'), (100, 300, INK2, 'GEMV')])
    NUM['fig9'] = {}
    t, z = med_rows(G10[('gv10', 'Y', 100, 'zero')]); m = (t >= -5) & (t <= 400)
    ax.plot(t[m], z[m], color=ZERO_C, lw=1.5, ls=(0, (4, 2)), label='zero data → HBM GEMV')
    for x, c, lab in (('Z', L2_C, 'L2 GEMV'), ('Y', HBM_C, 'HBM GEMV')):
        t, u = med_rows(G10[('gv10', x, 100, 'urand')]); rec = first_stay(t, u, 100, 1950)
        txt = 'back to max only when the GEMV stops' if rec >= 190 else f'back to max {rec:.0f} ms after the spike'
        ax.plot(t[m], u[m], color=c, lw=1.8, label=f'random data → {lab}: {txt}')
        NUM['fig9'][lab] = dict(back_to_1950_after_burst_ms=rec)
    for e in (100, 300): ax.axvline(e, color=INK2, lw=0.8, ls=(0, (1, 2)))
    ax.legend(loc='lower right', fontsize=9, frameon=True, facecolor='white', edgecolor='none', framealpha=1, title='MMA spike data → work after it', title_fontsize=9)
    ax.set_xlim(-5, 405); ax.set_ylim(1480, 2000)
    ax.set_xlabel('time since the MMA spike started (ms)'); ax.set_ylabel('SM clock (MHz)')
    save(fig, 'fig9_clock_after_mma_spike.png')


# ---------------- fig 10: old Figs 5, 6 and 7 in one figure. (a) GEMV throughput after a random-data spike, as % of the rate after a
# zero-data spike, HBM and L2 on one axis. (b) the SM clock under the same runs (was fig9).
def fig_gemv_merged(throughput_only=False):
    """throughput_only=True -> fig10_1: panel (a) alone (old Figs 5 and 6 merged), no clock panel."""
    if throughput_only:
        fig, at = plt.subplots(figsize=(7.5, 4.3)); ac = None
    else:
        fig, (at, ac) = plt.subplots(1, 2, figsize=(13, 4.3), gridspec_kw=dict(wspace=0.22))
    NUM['fig10'] = {}
    at.axhline(100, color=ZERO_C, lw=1.5, ls=(0, (4, 2)))
    at.text(300, 100.4, 'after a zero-data spike (no cap)', color=INK2, ha='right', va='bottom', fontsize=9)
    for x, c, lab in (('Y', HBM_C, 'HBM GEMV'), ('Z', L2_C, 'L2 GEMV')):
        a, b, ru = windows(G10[('gv10', x, 100, 'urand')]); _, _, rz = windows(G10[('gv10', x, 100, 'zero')])
        rel = 100 * ru / rz
        xs = np.c_[a, b].ravel(); ys = np.repeat(rel, 2)
        at.fill_between(xs, ys, 100, color=c, alpha=0.12, lw=0)
        at.plot(xs, ys, color=c, lw=2.0)
        extra = float(np.sum((rz - ru) * (b - a) * 1e-3)) / float(np.mean(rz)) * 1e3
        NUM['fig10'][lab] = dict(first10_rel_pct=float(rel[0]), extra_ms=extra)
        if x == 'Z': at.text(104, rel[0] - 0.6, f'{lab}: {100 - rel[0]:.0f} % slower at first, +{extra:.1f} ms in total', color=c, ha='left', va='top', fontsize=9.5)
        else: at.text(300, 99.3, f'{lab}: < 1 % slower', color=c, ha='right', va='top', fontsize=9.5)
    at.set_xlim(98, 302); at.set_ylim(83, 102)
    at.set_xlabel('time since the MMA spike started (ms)'); at.set_ylabel('GEMV throughput after a random-data spike\n(% of after a zero-data spike)')
    if throughput_only:
        save(fig, 'fig10_1_gemv_throughput.png'); return
    at.set_title('(a) GEMV throughput', loc='left', fontsize=10.5, color=INK)
    t, z = med_rows(G10[('gv10', 'Y', 100, 'zero')]); m = (t >= -5) & (t <= 400)
    ac.axvspan(0, 100, color='#000000', alpha=0.05, lw=0, zorder=0)
    ac.text(50, 2003, 'MMA spike', color=INK, ha='center', va='top', fontsize=9.5, fontweight='bold')
    ac.text(200, 2003, 'GEMV', color=INK2, ha='center', va='top', fontsize=9.5, fontweight='bold')
    ac.plot(t[m], z[m], color=ZERO_C, lw=1.5, ls=(0, (4, 2)), label='zero data → HBM GEMV')
    for x, c, lab in (('Z', L2_C, 'L2 GEMV'), ('Y', HBM_C, 'HBM GEMV')):
        t, u = med_rows(G10[('gv10', x, 100, 'urand')]); rec = first_stay(t, u, 100, 1950)
        txt = 'max only after it stops' if rec >= 190 else f'max {rec:.0f} ms after the spike'
        ac.plot(t[m], u[m], color=c, lw=1.8, label=f'random → {lab}: {txt}')
        NUM['fig10'][lab]['back_to_1950_after_burst_ms'] = rec
    ac.axvline(300, color=INK2, lw=0.8, ls=(0, (1, 2)))
    ac.legend(loc='lower right', fontsize=8.8, frameon=True, facecolor='white', edgecolor='none', framealpha=1)
    ac.set_xlim(-5, 405); ac.set_ylim(1380, 2010)
    ac.set_xlabel('time since the MMA spike started (ms)'); ac.set_ylabel('SM clock (MHz)')
    ac.set_title('(b) SM clock', loc='left', fontsize=10.5, color=INK)
    save(fig, 'fig10_gemv_throughput_clock.png')


# ---------------- fig10_2: old Figs 5 and 6 side by side (HBM left, L2 right), absolute TB/s, same y span on both panels
def fig_gemv_side_by_side():
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.0), gridspec_kw=dict(wspace=0.25))
    for at, (x, c, lab) in zip(axs, (('Y', HBM_C, 'HBM GEMV'), ('Z', L2_C, 'L2 GEMV'))):
        a, b, ru = windows(G10[('gv10', x, 100, 'urand')]); _, _, rz = windows(G10[('gv10', x, 100, 'zero')])
        extra = float(np.sum((rz - ru) * (b - a) * 1e-3)) / float(np.mean(rz)) * 1e3
        xs = np.c_[a, b].ravel(); yu, yz = np.repeat(ru, 2), np.repeat(rz, 2)
        at.fill_between(xs, yu, yz, color=c, alpha=0.15, lw=0)
        at.plot(xs, yz, color=ZERO_C, lw=1.6, ls=(0, (4, 2)), label='after a zero-data spike')
        at.plot(xs, yu, color=c, lw=2.0, label='after a random-data spike')
        top_y = round(float(rz.max()) + 0.3, 1)
        at.set_xlim(95, 305); at.set_ylim(top_y - SPAN, top_y)
        at.set_xlabel('time since the MMA spike started (ms)'); at.set_ylabel(f'{lab} throughput (TB/s)')
        at.set_title(f'({"a" if x == "Y" else "b"}) {lab}', loc='left', fontsize=10.5, color=INK)
        note = '< 1 % slower' if x == 'Y' else f'{100 * (1 - ru[0] / rz[0]):.0f} % slower at first, +{extra:.1f} ms in total'
        at.text(175, top_y - 0.45 * SPAN, note, color=c, ha='left', va='center', fontsize=10)
        if x == 'Y': at.legend(loc='lower right', fontsize=9)
    save(fig, 'fig10_2_gemv_throughput_side_by_side.png')


# ---------------- fig10_3: clock and throughput overlaid (Keisuke #7: same gv10 runs). Both as % of the zero-data run, one y axis.
def fig_gemv_overlay(xmax=300, right_axis=True):
    """Doc Figure 5. xmax=300: fig10_3 (the GEMV window). xmax=350: fig10_4, also 50 ms of idle after the GEMV stops.
    Marks: the SM clock drop at the start of the GEMV, and the time the SM clock is back to max (>= 1950 MHz from then on)."""
    key = ('fig10_3' if xmax <= 300 else 'fig10_4') if right_axis else 'fig10_5'; NUM[key] = {}   # fig10_5: (b) without the right y axis
    fig, axs = plt.subplots(1, 2, figsize=(12 if xmax <= 300 else 13, 4.2 if key == 'fig10_3' else 4.4), sharey=True, gridspec_kw=dict(wspace=0.12))
    for ax, (x, c, lab) in zip(axs, (('Y', HBM_C, 'HBM GEMV'), ('Z', L2_C, 'L2 GEMV'))):
        u, z = G10[('gv10', x, 100, 'urand')], G10[('gv10', x, 100, 'zero')]
        t, cu = med_rows(u); _, cz = med_rows(z)
        k = 10   # 1 ms running mean of the 0.1 ms bins
        rc = 100 * np.convolve(cu, np.ones(k) / k, 'same') / np.convolve(cz, np.ones(k) / k, 'same')
        m = (t >= 0) & (t <= xmax)
        a, b, ru = windows(u); _, _, rz = windows(z); rel = 100 * ru / rz
        xs = np.c_[a, b].ravel(); ys = np.repeat(rel, 2)
        rec = 100 + first_stay(t, cu, 100, 1950)            # SM clock back to max, ms since the spike started
        drop = float(np.nanmean(rc[(t >= 100) & (t < 110)]))
        marks = key != 'fig10_3'                            # fig10_3 = the committed design (no marks); fig10_4 / fig10_5 add them
        ax.axvspan(0, 100, color='#000000', alpha=0.05, lw=0, zorder=0)
        ax.axhline(100, color=ZERO_C, lw=1.2, ls=(0, (4, 2)))
        ax.plot(t[m], rc[m], color=INK2, lw=1.3, label='SM clock')
        ax.plot(xs, ys, color=c, lw=2.2, label=f'{lab} throughput')
        hdr = dict(color='#333333', ha='center', va='top', fontsize=9.5, fontweight=600)
        ax.text(50, 102.6, 'MMA SPIKE', **hdr); ax.text(200, 102.6, 'GEMV', **hdr)
        if xmax > 300: ax.text((300 + xmax) / 2, 102.6, 'IDLE', **hdr); ax.axvline(300, color=INK2, lw=0.6, ls=(0, (1, 2)))
        if marks:   # the clock drop the GEMV starts with, and the SM clock back to max
            ax.annotate('', xy=(106, drop), xytext=(106, 100), arrowprops=dict(arrowstyle='->', color=INK2, lw=0.9, shrinkA=0, shrinkB=0))
            ax.text(103, (drop + 100) / 2, f'SM clock\n{drop - 100:.0f} %', color=INK2, ha='right', va='center', fontsize=9)
            ax.axvline(rec, ymax=0.93, color=c, lw=1.0, ls=(0, (3, 2)))
            ax.text(rec - 1.5, 77, 'SM clock back to max', color=c, rotation=90, ha='right', va='bottom', fontsize=9)
        ax.set_xlim(0, xmax + 2); ax.set_ylim(76 if marks else 80, 103)
        ax.set_xlabel('time since the MMA spike started (ms)')
        ax.set_title(f'({"a" if x == "Y" else "b"}) {lab}', loc='left', fontsize=10.5, color=INK)
        ax.legend(loc='lower left', fontsize=9.5, bbox_to_anchor=(0.0, 0.0)) if marks else ax.legend(loc='lower right', fontsize=9.5)
        NUM[key][lab] = dict(clock_rel_100_110=drop, tput_rel_first10=float(rel[0]), sm_clock_back_to_max_ms_since_spike_start=rec)
    axs[0].set_ylabel('relative to zero-data spike (%)')
    if right_axis:
        axs[1].yaxis.set_label_position('right'); axs[1].yaxis.tick_right(); axs[1].tick_params(axis='y', labelright=True, right=False)
        axs[1].set_ylabel('relative to zero-data spike (%)')
    axs[0].text(4, 100.3, 'zero-data spike (no cap)', color=INK2, ha='left', va='bottom', fontsize=9)
    save(fig, f'{key}_gemv_clock_throughput_overlay.png')
    print(NUM[key])


# ---------------- fig10_6: doc Figure 5 with two y axes per panel: SM clock (MHz, left) and GEMV throughput (TB/s, right).
# The two axes span the same fraction (76-103 %) of the max clock and of the zero-data GEMV rate, so the lines compare as in fig10_3.
def fig_gemv_overlay_twin(xmax=300):
    fig, axs = plt.subplots(1, 2, figsize=(13.5, 4.4), gridspec_kw=dict(wspace=0.42))
    NUM['fig10_6'] = {}
    for ax, (x, c, lab) in zip(axs, (('Y', HBM_C, 'HBM GEMV'), ('Z', L2_C, 'L2 GEMV'))):
        u, z = G10[('gv10', x, 100, 'urand')], G10[('gv10', x, 100, 'zero')]
        t, cu = med_rows(u)
        k = 10   # 1 ms running mean of the 0.1 ms bins
        cs = np.convolve(cu, np.ones(k) / k, 'same')
        m = (t >= 0) & (t <= xmax)
        a, b, ru = windows(u); _, _, rz = windows(z)
        zr = float(np.median(rz)); rec = 100 + first_stay(t, cu, 100, 1950)
        tx = ax.twinx(); tx.grid(False)
        ax.axvspan(0, 100, color='#000000', alpha=0.05, lw=0, zorder=0)
        ax.plot(t[m], cs[m], color=INK2, lw=1.3, label='SM clock')
        xs = np.c_[a, b].ravel()
        tx.plot(xs, np.repeat(rz, 2), color=c, lw=1.2, ls=(0, (4, 2)), alpha=0.8, label='GEMV, zero data')
        tx.plot(xs, np.repeat(ru, 2), color=c, lw=2.2, label='GEMV, random data')
        lo, hi = 0.76, 1.03
        ax.set_ylim(lo * MAXC, hi * MAXC); tx.set_ylim(lo * zr, hi * zr)
        ax.set_xlim(0, xmax + 2)
        hdr = dict(color='#333333', ha='center', va='top', fontsize=9.5, fontweight=600)
        ax.text(50, (hi - 0.004) * MAXC, 'MMA SPIKE', **hdr); ax.text(200, (hi - 0.004) * MAXC, 'GEMV', **hdr)
        ax.axvline(rec, ymax=0.93, color=c, lw=1.0, ls=(0, (3, 2)))
        ax.text(rec - 1.5, (lo + 0.005) * MAXC, 'SM clock back to max', color=c, rotation=90, ha='right', va='bottom', fontsize=9)
        ax.set_xlabel('time since the MMA spike started (ms)')
        ax.set_ylabel('SM clock (MHz)', color=INK2)
        tx.set_ylabel(f'{lab} throughput (TB/s)', color=c); tx.tick_params(axis='y', colors=c, length=0)
        for sp in ('top',): tx.spines[sp].set_visible(False)
        tx.spines['right'].set_visible(False)
        ax.set_title(f'({"a" if x == "Y" else "b"}) {lab}', loc='left', fontsize=10.5, color=INK)
        NUM['fig10_6'][lab] = dict(zero_rate_TBps=zr, first10_TBps=float(ru[0]), sm_clock_back_to_max_ms_since_spike_start=rec)
    from matplotlib.lines import Line2D   # one legend under both panels (line colours of the GEMV follow the panel)
    fig.legend([Line2D([], [], color=INK2, lw=1.3), Line2D([], [], color='#333333', lw=2.2), Line2D([], [], color='#333333', lw=1.2, ls=(0, (4, 2)))],
               ['SM clock (left axis)', 'GEMV throughput after a random-data spike (right axis)', 'GEMV throughput after a zero-data spike (right axis)'],
               loc='lower center', bbox_to_anchor=(0.5, -0.13), ncol=3, fontsize=9.5, frameon=False)
    save(fig, 'fig10_6_gemv_clock_throughput_twin_axes.png')
    print(NUM['fig10_6'])


def sm_share():
    """MMA throughput of n SMs against all 148 under the cap: n (1 - loss_n) / (148 (1 - loss_148)), per window,
    from the cap-loss table of results/mma_per_cycle_by_sm_count.md (rate ratio random / zero data, so the clock is included)."""
    src = os.environ.get('MMA_PER_CYCLE_MD') or os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'mma_per_cycle_by_sm_count.md')
    rows = {}
    for l in open(src):
        m = re.match(r'\| (\d+) \| ([-\d.]+) \[[^]]*\] \| ([-\d.]+) \[[^]]*\] \| ([-\d.]+) \[', l)
        if m: rows[int(m.group(1))] = [float(m.group(i)) for i in (2, 3, 4)]
    NUM['sm_share'] = {n: [round(n * (1 - a / 100) / (148 * (1 - b / 100)), 3) for a, b in zip(v, rows[148])] for n, v in rows.items()}
    print('\nMMA throughput of n SMs / 148 SMs under the cap (windows 0-40, 40-400, 400-1200 ms):')
    for n, v in NUM['sm_share'].items(): print(f'  {n:3d}: ' + ', '.join(f'{x:.3f}' for x in v))


def summary():
    """The doc numbers of sections 1-5, from NUM."""
    print('\nDoc numbers (sections 1-5):')
    print(json.dumps({k: NUM[k] for k in ('fig0', 'fig1', 'fig1_1', 'fig1_3', 'fig2', 'fig4_1', 'fig9', 'fig10', 'fig10_3', 'fig10_6') if k in NUM}, indent=1, default=float))


if __name__ == '__main__':
    if len(sys.argv) > 1:   # build only the named figures, e.g. fig0 fig2
        for f in sys.argv[1:]: {'fig0': lambda: fig0(with_code=False), 'fig1_1': lambda: fig1(with_recovery=True), 'fig0_3': lambda: fig0(with_code=False, name='fig0_3_throughput.png', peak_label='data-sheet peak'), 'fig1_3': fig1_step,'fig2': fig2, 'fig2_shaded': lambda: fig2(shaded=True), 'fig2_panels': lambda: fig2_alt('panels'), 'fig2_strips': lambda: fig2_alt('strips'), 'fig2_labeled': lambda: fig2_alt('labeled'),
                                 'fig10': fig_gemv_merged, 'fig10_1': lambda: fig_gemv_merged(throughput_only=True), 'fig10_2': fig_gemv_side_by_side, 'fig10_3': fig_gemv_overlay, 'fig10_4': lambda: fig_gemv_overlay(350), 'fig10_5': lambda: fig_gemv_overlay(right_axis=False), 'fig10_6': fig_gemv_overlay_twin, 'sm_share': sm_share}[f]()
        sys.exit(0)
    fig0(); fig0(with_code=False); fig1(); fig1(with_recovery=True); fig2(); fig4(); fig4(with_recovery=True); fig5()
    fig_clock_tput('Y', HBM_C, 'HBM GEMV', 'fig7_hbm_clock_throughput.png', show_lost=False)
    fig_clock_tput('Z', L2_C, 'L2 GEMV', 'fig8_l2_clock_throughput.png', show_lost=True)
    fig9(); fig_gemv_merged(); fig_gemv_overlay(); sm_share()
    # the versions in the doc of 2026-12-03: Figures 1, 2, 3 and 5 (results/doc_figs.md)
    fig0(with_code=False, name='fig0_3_throughput.png', peak_label='data-sheet peak'); fig1_step(); fig2_alt('labeled')
    fig_gemv_overlay(350); fig_gemv_overlay(right_axis=False); fig_gemv_overlay_twin(); summary()
    json.dump(NUM, open(os.path.join(OUT, 'numbers_spike_gemv.json'), 'w'), indent=1, default=float)
