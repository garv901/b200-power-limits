"""Figures of the fp8 ridge study (results/ridge_fp8.md): kernel/ridge/ridge.cu dtype=fp8, arm opt, n = 148, sets ridge_fp8 and
ridge_fp8_roof. Values come from ridge.fp8curve() (per board: median over rounds; plots: median and [min, max] over boards).
Usage (from analysis/):  LM_DATA=<data dir> python3 ridge_fp8_figs.py [--out <dir>]   -> <dir>/ridge_fp8_*.png (default results/fig/ridge/)"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import ridge

OUT = sys.argv[sys.argv.index('--out') + 1] if '--out' in sys.argv else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'fig', 'ridge')
os.makedirs(OUT, exist_ok=True)
INK, INK2, GRID, BLUE, ORANGE, AQUA = '#0b0b0b', '#52514e', '#e4e3df', '#2a78d6', '#eb6834', '#1baf7a'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': GRID, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6,
                     'axes.spines.top': False, 'axes.spines.right': False, 'lines.linewidth': 2, 'legend.frameon': False})
INF_X = 8192


def stat(c, n, d, f, Is):
    v = [c.get((n, d, I), {}).get(f, []) for I in Is]
    return np.array([[np.median(x), min(x), max(x)] if x else [np.nan] * 3 for x in v])


def xs(Is): return np.array([INF_X if I == 'inf' else int(I) for I in Is], float)


def xaxis(ax, Is):
    ax.set_xscale('log', base=2); ticks = [128, 256, 512, 1024, 2048, 4096, INF_X]
    ax.set_xticks(ticks); ax.set_xticklabels([str(t) for t in ticks[:-1]] + ['pure\nMMA'], fontsize=8)
    ax.minorticks_off(); ax.set_xlabel('arithmetic intensity I (tensor FLOP per HBM byte)')


def line(ax, x, M, **kw):
    ax.errorbar(x, M[:, 0], yerr=[M[:, 0] - M[:, 1], M[:, 2] - M[:, 0]], elinewidth=1, capsize=0, **kw)


def legend(ax): ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1.0), fontsize=8, borderaxespad=0)


def note(fig, txt): fig.text(0.01, 0.01, txt, color=INK2, fontsize=8, ha='left', va='bottom')


def main():
    c, A = ridge.fp8curve(); BW, P = float(np.median(A['BW'])), float(np.median(A['P'])); rI = P / BW
    Is = [I for I in ('128', '256', '384', '512', '640', '768', '1024', '1280', '1536', '2048', '3072', '4096', 'inf') if (148, 'urand', I) in c]
    x = xs(Is); xx = np.geomspace(100, 4400, 300)
    sub = 'Measured roofline: %.2f TB/s and %.0f TFLOP/s (zero data, I = 0 and I = inf, n = 148). Ridge at I = %.0f. Median and range over boards.' % (BW, P, rI)
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    ax.plot(xx, np.minimum(xx * BW, P), color=INK, lw=1.6, label='measured roofline')
    ax.plot([INF_X / 1.15, INF_X * 1.15], [P, P], color=INK, lw=1.6); ax.axvline(rI, color=INK2, lw=0.9, ls=':', label='ridge I = %.0f' % rI)
    line(ax, x, stat(c, 148, 'zero', 'A_main', Is), color=INK2, ls='--', marker='o', ms=4, mfc='w', label='zero data')
    line(ax, x, stat(c, 148, 'urand', 'A_main', Is), color=BLUE, marker='o', ms=4, label='random data (urand)')
    Ix = [I for I in Is if (148, 'urandx', I) in c]
    if Ix: line(ax, xs(Ix), stat(c, 148, 'urandx', 'A_main', Ix), color=ORANGE, marker='s', ms=4, ls=':', label='full random bytes (urandx)')
    xaxis(ax, Is); ax.set_ylim(0, P * 1.08); ax.set_ylabel('fp8 tensor throughput (TFLOP/s)'); legend(ax)
    fig.tight_layout(rect=(0, 0.04, 1, 1)); note(fig, sub); fig.savefig(f'{OUT}/ridge_fp8_roofline.png', dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    ax.axhline(100, color=INK, lw=1.2, label='measured roofline (100 %)')
    line(ax, x, stat(c, 148, 'urand', 'share', Is), color=BLUE, marker='o', ms=4, label='random data: share of the roofline')
    line(ax, x, stat(c, 148, 'urand', 'rowclk', Is), color=AQUA, marker='o', ms=4, mfc='w', ls='--', label='random data: share of the roofline at the row clock')
    line(ax, x, stat(c, 148, 'zero', 'share', Is), color=INK2, marker='o', ms=4, mfc='w', ls=':', label='zero data: share of the roofline')
    ax.axvline(rI, color=INK2, lw=0.9, ls=':'); xaxis(ax, Is); ax.set_ylim(30, 106); ax.set_ylabel('share (%)'); legend(ax)
    fig.tight_layout(rect=(0, 0.04, 1, 1)); note(fig, 'Row clock = the probe clock of the same row. ' + sub.split('. ')[0] + '.'); fig.savefig(f'{OUT}/ridge_fp8_share.png', dpi=160); plt.close(fig)

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8.6, 6), sharex=True)
    for d, col, lab, ls in (('urand', BLUE, 'random data', '-'), ('zero', INK2, 'zero data', '--')):
        line(a1, x, stat(c, 148, d, 'mhz_true', Is), color=col, marker='o', ms=4, ls=ls, label=lab)
        line(a2, x, stat(c, 148, d, 'P_W', Is), color=col, marker='o', ms=4, ls=ls, label=lab)
    a2.axhline(1000, color=INK, lw=1.2, ls=':', label='power cap 1000 W')
    a1.set_ylabel('SM clock (MHz)'); a1.set_ylim(0, 2100); a2.set_ylabel('board power (W)'); a2.set_ylim(0, 1150); xaxis(a2, Is); a1.axvline(rI, color=INK2, lw=0.9, ls=':'); a2.axvline(rI, color=INK2, lw=0.9, ls=':')
    legend(a1); legend(a2); fig.tight_layout(rect=(0, 0.03, 1, 1)); note(fig, 'fp8, opt, n = 148. Median and range over boards.'); fig.savefig(f'{OUT}/ridge_fp8_clock_power.png', dpi=160); plt.close(fig)
    print('wrote', *[f'{OUT}/ridge_fp8_{n}.png' for n in ('roofline', 'share', 'clock_power')])


if __name__ == '__main__':
    main()
