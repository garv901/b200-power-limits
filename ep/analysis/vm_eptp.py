"""EP4 vs TP4 on the Lor 4x B200 VM (ep/vm/run_vm.sh).  python ep/analysis/vm_eptp.py DATA_DIR
Slowdown R = pass time (urand or real) / pass time (zero), same block, same config. Blocks rotate the GPU order.
"""
import json, os, sys
import numpy as np

D = sys.argv[1]
CFGS = [('none', 1.0), ('persistent', 1.5)]
gpus = [l.split(',')[1].strip() for l in open(os.path.join(D, 'gpus.csv'))]


def rows(b):
    f = os.path.join(D, b, 'runs.jsonl')
    return [json.loads(l) for l in open(f)] if os.path.exists(f) else []


def pms(r):
    return max(a['pass_ms_med'] for a in r['ranks'])


def cell(R, s, i, reg, d):
    v = [pms(r) for r in R if r['skew'] == s and r['imb'] == i and r['regime'] == reg and r['data'] == d]
    return np.mean(v) if v else np.nan


rots = ['0123', '1230', '2301', '3012']
print('# EP4 vs TP4, DeepSeek-V4-Pro prefill, Lor 4x B200 VM\n')
print('## Pass time (ms) and slowdown R = urand / zero, per block (GPU order rotated; EP straggler = first GPU)\n')
print('| block | straggler GPU | skew | regime | EP zero | EP urand | EP R | TP zero | TP urand | TP R | R_EP / R_TP |')
print('|---|---|---|---|---|---|---|---|---|---|---|')
agg = {}
for rot in rots:
    E, T = rows(f'ep_rot{rot}'), rows(f'tp_rot{rot}')
    if not E or not T:
        continue
    for (s, i) in CFGS:
        for reg in ('stream', 'rested'):
            ez, eu, tz, tu = cell(E, s, i, reg, 'zero'), cell(E, s, i, reg, 'urand'), cell(T, s, i, reg, 'zero'), cell(T, s, i, reg, 'urand')
            agg.setdefault((s, reg), []).append((ez, eu, tz, tu))
            sg = gpus[int(rot[0])] if s != 'none' else '-'
            print(f'| {rot} | {sg} | {s} {i} | {reg} | {ez:.1f} | {eu:.1f} | {eu / ez:.3f} | {tz:.1f} | {tu:.1f} | {tu / tz:.3f} | {(eu / ez) / (tu / tz):.3f} |')

print('\n## Summary over blocks: mean [min, max]\n')
print('| skew | regime | EP zero | EP urand | EP R | TP zero | TP urand | TP R | R_EP - R_TP | EP faster than TP (urand) |')
print('|---|---|---|---|---|---|---|---|---|---|')
f = lambda x: f'{x.mean():.3f} [{x.min():.3f}, {x.max():.3f}]'
for (s, reg), v in agg.items():
    a = np.array(v)
    re, rt = a[:, 1] / a[:, 0], a[:, 3] / a[:, 2]
    print(f'| {s} | {reg} | {a[:, 0].mean():.0f} | {a[:, 1].mean():.0f} | {f(re)} | {a[:, 2].mean():.0f} | {a[:, 3].mean():.0f} | {f(rt)} | '
          f'{f(re - rt)} | {a[:, 3].mean() / a[:, 1].mean():.2f}x |')

E = rows('ep_rot0123')
if any(r['data'] == 'real' for r in E):
    print('\n## Real V4-Pro expert weights (EP, block 0123): real / zero vs urand / zero\n')
    for (s, i) in CFGS:
        for reg in ('stream', 'rested'):
            z, u, re = cell(E, s, i, reg, 'zero'), cell(E, s, i, reg, 'urand'), cell(E, s, i, reg, 'real')
            print(f'- {s} {reg}: urand {u / z:.3f}, real {re / z:.3f}')


def stages(b, r, rank):
    z = np.load(os.path.join(D, b, f"{r['run']}_rank{rank}.npz"))
    st = z['stage_ms']
    sel = st[1:] if st.shape[0] > 2 else st
    return np.median(sel.sum(1), axis=0), z


print('\n## Stage time per pass (ms), rank 0, block 0123, stream: zero -> urand (ratio)\n')
for arm, names in (('ep', ('attn', 'dispatch', 'experts', 'combine')), ('tp', ('attn', 'attn_ar', 'permute', 'experts', 'unpermute', 'moe_ar'))):
    R = rows(f'{arm}_rot0123')
    for (s, i) in CFGS:
        d = {}
        for data in ('zero', 'urand'):
            rr = [r for r in R if r['skew'] == s and r['regime'] == 'stream' and r['data'] == data]
            d[data] = np.mean([stages(f'{arm}_rot0123', r, 0)[0] for r in rr], axis=0)
        cells = ', '.join(f'{n} {d["zero"][k]:.0f}->{d["urand"][k]:.0f} ({d["urand"][k] / d["zero"][k]:.2f})' for k, n in enumerate(names))
        share = {n: d['zero'][k] / d['zero'].sum() for k, n in enumerate(names)}
        print(f'- {arm.upper()} {s}: {cells}; total {d["zero"].sum():.0f}->{d["urand"].sum():.0f}')

for arm, names in (('ep', ('attn', 'dispatch', 'experts', 'combine')), ('tp', ('attn', 'attn_ar', 'permute', 'experts', 'unpermute', 'moe_ar'))):
    R = rows(f'{arm}_probe')
    if not R:
        continue
    print(f'\n## {arm.upper()} probe block: true SM clock (MHz) per stage, rank 0, stream (probe slows GEMMs; clocks only)\n')
    print('| skew | data | ' + ' | '.join(names) + ' | experts cycles / zero |')
    print('|---|---|' + '---|' * (len(names) + 1))
    for (s, i) in CFGS:
        cz = None
        for data in ('zero', 'urand'):
            r = [r for r in R if r['skew'] == s and r['regime'] == 'stream' and r['data'] == data][0]
            z = np.load(os.path.join(D, f'{arm}_probe', f"{r['run']}_rank0.npz"))
            mhz, st = z['stage_mhz'], z['stage_ms']
            k = names.index('experts')
            cyc = np.nanmedian(st[:, :, k] * mhz[:, :, k])
            cz = cyc if data == 'zero' else cz
            print(f'| {s} | {data} | ' + ' | '.join(f'{x:.0f}' for x in np.nanmedian(mhz.reshape(-1, len(names)), axis=0)) + f' | {cyc / cz:.3f} |')

for arm in ('ep', 'tp'):
    R = rows(f'{arm}_noattn')
    if not R:
        continue
    print(f'\n## {arm.upper()} without attention\n')
    for (s, i) in CFGS:
        for reg in ('stream', 'rested'):
            z, u = cell(R, s, i, reg, 'zero'), cell(R, s, i, reg, 'urand')
            print(f'- {s} {reg}: zero {z:.0f} ms, urand {u:.0f} ms, R {u / z:.3f}')
