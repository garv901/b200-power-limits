"""Tables for the naive EP4 v4pro job (ep/jobs/naive_main.sbatch).
    python ep/analysis/naive.py /scratch/$USER/b200pl/ep-data/naive/<job>
Slowdown = pass time (data) / pass time (zero), same block, same config, matched repeat.
"""
import glob, json, os, sys
import numpy as np

D = sys.argv[1]
STAGES = ('attn', 'dispatch', 'experts', 'combine')


def rows(block):
    return [json.loads(l) for l in open(os.path.join(D, block, 'runs.jsonl'))]


def pass_ms(r):
    return max(a['pass_ms_med'] for a in r['ranks'])


def stage_sum(block, r, rank):
    f = os.path.join(D, block, f"{r['run']}_rank{rank}.npz")
    st = np.load(f)['stage_ms']
    sel = st[1:] if st.shape[0] > 2 else st          # skip the first pass when there are more than 2
    return np.median(sel.sum(1), axis=0)              # (4,) ms per pass


blocks = sorted(b for b in os.listdir(D) if os.path.isdir(os.path.join(D, b)) and b.startswith('rot'))
gpus = [l.split(',')[1].strip() for l in open(os.path.join(D, 'gpus.csv'))]
cfgs = [('none', 1.0), ('persistent', 1.5)]

print(f'# Naive EP4 v4pro, FP4 experts, job {os.path.basename(D.rstrip("/"))}\n')
print('## Pass time (ms, median over passes; max over ranks) and slowdown vs zero, by block\n')
print('| block (straggler GPU) | skew | regime | zero | urand | real | urand/zero | real/zero |')
print('|---|---|---|---|---|---|---|---|')
agg = {}
for b in blocks:
    rot = b[3:]
    strag = gpus[int(rot[0])]
    R = rows(b)
    for (s, i) in cfgs:
        for reg in ('stream', 'rested'):
            v = {d: [pass_ms(r) for r in R if r['skew'] == s and r['imb'] == i and r['regime'] == reg and r['data'] == d]
                 for d in ('zero', 'urand', 'real')}
            if not v['zero']:
                continue
            z, u, re = np.mean(v['zero']), np.mean(v['urand']), np.mean(v['real'])
            agg.setdefault((s, reg), []).append((z, u, re))
            print(f'| {b} ({strag if s != "none" else "-"}) | {s} {i} | {reg} | {z:.1f} | {u:.1f} | {re:.1f} | {u / z:.3f} | {re / z:.3f} |')

print('\n## Summary over the 4 blocks (mean, [min, max] of block ratios)\n')
print('| skew | regime | zero ms | urand ms | urand/zero | real/zero | skew cost zero | skew cost urand |')
print('|---|---|---|---|---|---|---|---|')
for (s, reg), v in agg.items():
    a = np.array(v)
    ru, rr = a[:, 1] / a[:, 0], a[:, 2] / a[:, 0]
    base = np.array(agg[('none', reg)])
    sk_z, sk_u = a[:, 0].mean() / base[:, 0].mean(), a[:, 1].mean() / base[:, 1].mean()
    print(f'| {s} | {reg} | {a[:, 0].mean():.1f} | {a[:, 1].mean():.1f} | {ru.mean():.3f} [{ru.min():.3f}, {ru.max():.3f}] | '
          f'{rr.mean():.3f} [{rr.min():.3f}, {rr.max():.3f}] | {sk_z:.3f} | {sk_u:.3f} |')

print('\n## Stage times per pass, rank 0 (the straggler under persistent skew), block rot0123, stream\n')
print('| skew | data | ' + ' | '.join(STAGES) + ' | sum |')
print('|---|---|' + '---|' * 5)
R = rows(blocks[0])
for (s, i) in cfgs:
    for d in ('zero', 'urand', 'real'):
        rr = [r for r in R if r['skew'] == s and r['regime'] == 'stream' and r['data'] == d]
        if not rr:
            continue
        st = np.mean([stage_sum(blocks[0], r, 0) for r in rr], axis=0)
        print(f'| {s} | {d} | ' + ' | '.join(f'{x:.1f}' for x in st) + f' | {st.sum():.1f} |')

for extra in ('noattn', 'probe'):
    if not os.path.isdir(os.path.join(D, extra)):
        continue
    R = rows(extra)
    print(f'\n## Block {extra}\n')
    if extra == 'noattn':
        print('| skew | regime | zero | urand | real | urand/zero | real/zero |')
        print('|---|---|---|---|---|---|---|')
        for (s, i) in cfgs:
            for reg in ('stream', 'rested'):
                if not any(r['skew'] == s for r in R):
                    continue
                v = {d: np.mean([pass_ms(r) for r in R if r['skew'] == s and r['regime'] == reg and r['data'] == d]) for d in ('zero', 'urand', 'real')}
                print(f'| {s} | {reg} | {v["zero"]:.1f} | {v["urand"]:.1f} | {v["real"]:.1f} | {v["urand"] / v["zero"]:.3f} | {v["real"] / v["zero"]:.3f} |')
    else:
        print('True SM clock (MHz) per stage, rank 0, median over passes and layers; cycles ratio = (ms x MHz) data / zero.')
        print('The probe slows the GEMMs (it shares one SM), so these times are not the headline times.\n')
        print('| skew | regime | data | ' + ' | '.join(f'{s} MHz' for s in STAGES) + ' | layer-0 experts MHz | experts cycles / zero | attn cycles / zero |')
        print('|---|---|---|' + '---|' * 7)
        for (s, i) in cfgs:
            for reg in ('stream', 'rested'):
                cyc = {}
                for d in ('zero', 'urand', 'real'):
                    r = [r for r in R if r['skew'] == s and r['regime'] == reg and r['data'] == d]
                    if not r:
                        continue
                    r = r[0]
                    z = np.load(os.path.join(D, extra, f"{r['run']}_rank0.npz"))
                    mhz, st = z['stage_mhz'], z['stage_ms']
                    med = np.nanmedian(mhz.reshape(-1, 4), axis=0)
                    cyc[d] = (np.nanmedian((st * mhz).reshape(-1, 4), axis=0))
                    l0 = np.nanmedian(mhz[:, 0, 2])
                    rel = cyc[d] / cyc['zero'] if 'zero' in cyc else [np.nan] * 4
                    print(f'| {s} | {reg} | {d} | ' + ' | '.join(f'{x:.0f}' for x in med) + f' | {l0:.0f} | {rel[2]:.3f} | {rel[0]:.3f} |')
