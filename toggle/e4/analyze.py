"""E4 analysis: real-weight decode GEMV (gemv_g*.csv) and MMA+GEMV co-location with real W (coloc_<w>_g*.jsonl).
python -I toggle/e4/analyze.py <data dir> [fig dir]"""
import sys, glob, os, csv, json
from collections import defaultdict
import numpy as np
D = sys.argv[1]; F = sys.argv[2] if len(sys.argv) > 2 else None
MODEL = {'bf16': 16.4e9, 'fp8': 8.2e9 * 1.0078, 'fp4': 4.1e9 * 1.0313}   # Qwen3-8B weight bytes per token in each format (+ scales)
G = defaultdict(list)
for f in sorted(glob.glob(f'{D}/gemv_g*.csv')):
    for r in csv.DictReader(open(f)):
        for c in ('gbps', 'gelem_s', 'board_w', 'pm_w', 'tg', 'tm', 'sm_mhz', 'mem_mhz', 'check'): r[c] = float(r[c])
        G[(r['fmt'], r['data'])].append(r)
m = lambda v, c: float(np.mean([x[c] for x in v])); sd = lambda v, c: float(np.std([x[c] for x in v], ddof=1)) if len(v) > 1 else float('nan')
if G:
    print('## Decode GEMV (4 GiB W, K = 4096)\n\nboards:', sorted({r['bus'] for v in G.values() for r in v}))
    print('\n| fmt | data | GB/s | Gweights/s | tok/s Qwen3-8B | board W | sd | vs zero | HBM rail W | vs zero | SM MHz | HBM C | reasons | pJ/B (board) | check | n |')
    print('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
    for fmt in ('bf16', 'fp8', 'fp4'):
        z = G.get((fmt, 'zero'))
        for d in ('zero', 'rand', 'real', 'qwen'):
            v = G.get((fmt, d))
            if not v: continue
            rs = '|'.join(sorted({x['reasons'] for x in v}))
            print(f'| {fmt} | {d} | {m(v,"gbps"):.0f} | {m(v,"gelem_s"):.0f} | {m(v,"gbps")*1e9/MODEL[fmt]:.0f} | {m(v,"board_w"):.1f} | {sd(v,"board_w"):.1f} | '
                  f'{m(v,"board_w")-m(z,"board_w"):+.1f} | {m(v,"pm_w"):.1f} | {m(v,"pm_w")-m(z,"pm_w"):+.1f} | {m(v,"sm_mhz"):.0f} | {m(v,"tm"):.1f} | {rs} | '
                  f'{m(v,"board_w")/(m(v,"gbps")*1e9)*1e12:.1f} | {max(x["check"] for x in v):.1e} | {len(v)} |')
C = defaultdict(list)
for f in sorted(glob.glob(f'{D}/coloc_*_g*.jsonl')):
    w = os.path.basename(f).split('_')[1]
    for l in open(f):
        r = json.loads(l)
        r['arm'] = ('Ap' if not r.get('patb') else f"S{r['nh']}") + '-' + r['pat'].split(',')[1][0]
        if r.get('reset_ok', True): C[(w, r['arm'], r['data'])].append(r)
out = {}
if C:
    print('\n## Co-location (MMA + GEMV, qgk arms), median over rounds and boards\n')
    print('| GEMV W | arm | MMA data | total ms | board W | MMA clock | GEMV clock | n |'); print('|---|---|---|---|---|---|---|---|')
    md = lambda v, c: float(np.median([x[c] for x in v]))
    for k in sorted(C):
        v = C[k]; pw = np.median([x['energy_J'] / x['total_ms'] * 1e3 for x in v])
        ck = lambda kind: np.median([x['ph_clk_med'][i] for x in v for i, kk in enumerate(x['ph_kind']) if kk in kind] or [np.nan])
        print(f'| {k[0]} | {k[1]} | {k[2]} | {md(v,"total_ms"):.1f} | {pw:.0f} | {ck((1,3)):.0f} | {ck((9,10,11,12)):.0f} | {len(v)} |')
    print('\n| GEMV W | co-runner | gain urand MMA | gain zero MMA | cap part |'); print('|---|---|---|---|---|')
    for w in sorted({k[0] for k in C}):
        for x, n in (('Y', 64), ('Z', 96)):
            g = {}
            for d in ('urand', 'zero'):
                a, s = C.get((w, f'Ap-{x}', d)), C.get((w, f'S{n}-{x}', d))
                if a and s: g[d] = np.median([r['total_ms'] for r in a]) / np.median([r['total_ms'] for r in s]) - 1
            if len(g) == 2:
                cp = (1 + g['urand']) / (1 + g['zero']) - 1; out[(w, x)] = (g['urand'], g['zero'], cp)
                print(f'| {w} | {x} (S{n}) | {100*g["urand"]:+.1f} % | {100*g["zero"]:+.1f} % | {100*cp:+.1f} % |')
if F and G:
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    os.makedirs(F, exist_ok=True); plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    DS = ['zero', 'real', 'qwen', 'rand']; col = {'zero': '#BBBBBB', 'real': '#0072B2', 'qwen': '#56B4E9', 'rand': '#D55E00'}
    lab = {'zero': 'zero bytes', 'real': 'Qwen3-8B weights', 'qwen': 'Qwen3-30B-A3B-FP8 shipped', 'rand': 'random bytes'}
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6)); xs = np.arange(3); w = 0.2
    for i, d in enumerate(DS):
        for a, c in zip(ax, ('board_w', 'pm_w', 'gbps')):
            y = [m(G[(f, d)], c) if (f, d) in G else np.nan for f in ('bf16', 'fp8', 'fp4')]
            a.bar(xs + (i - 1.5) * w, y, w, color=col[d], label=lab[d])
    for a, t in zip(ax, ('Board power (W)', 'HBM rail power (W)', 'GEMV bandwidth (GB/s)')):
        a.set_xticks(xs); a.set_xticklabels(['bf16', 'fp8 e4m3', 'fp4 e2m1']); a.set_ylabel(t)
    ax[0].axhline(1000, color='0.5', ls='--', lw=1); h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, fontsize=8, ncol=4, loc='upper center')
    ax[2].set_title('fp4: kernel is decode-bound (2.2 TB/s)', fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig(f'{F}/gemv_power.png', dpi=160); plt.close(fig); print('\nwrote', F)
if F and out:
    fig, ax = plt.subplots(figsize=(6.5, 3.4)); ws = [w for w in ('zero', 'real', 'rnz') if (w, 'Z') in out]
    cw = {'zero': '#BBBBBB', 'real': '#0072B2', 'rnz': '#D55E00'}; lw = {'zero': 'GEMV W = zero', 'real': 'GEMV W = Qwen3-8B bf16', 'rnz': 'GEMV W = random bf16 (old qgk fill)'}
    xs = np.arange(4); w = 0.26
    for i, wv in enumerate(ws):
        y = [100 * out[(wv, 'Z')][0], 100 * out[(wv, 'Z')][2], 100 * out[(wv, 'Y')][0], 100 * out[(wv, 'Y')][2]]
        ax.bar(xs + (i - 1) * w, y, w, color=cw[wv], label=lw[wv])
    ax.axhline(0, color='k', lw=0.8); ax.set_xticks(xs)
    ax.set_xticklabels(['L2 GEMV (S96-Z)\ngain, urand MMA', 'L2 GEMV\ncap part', 'HBM GEMV (S64-Y)\ngain, urand MMA', 'HBM GEMV\ncap part'], fontsize=8)
    ax.set_ylabel('co-location gain vs sequential (%)'); ax.legend(frameon=False, fontsize=8)
    ax.set_title('Zero GEMV weights overstate the co-location gain', fontsize=10)
    fig.tight_layout(); fig.savefig(f'{F}/coloc_gain.png', dpi=160); plt.close(fig)
