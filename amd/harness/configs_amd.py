"""Config sets for build/amd/burst (MI300X): python3 amd/harness/configs_amd.py -> cfg/<set>_r<rank>.txt (ranks 0..3).

The same conventions as harness/configs.py (it reuses rounds, PAIR, LX and L10 from there): one launch per line, 2 s idle
before each launch, urand/zero pairs adjacent, ABAB rounds, one seed per (set, rank). Set names start with amd_.
MI300X has 304 CUs in 8 XCDs (38 each). n = CUs that run, spread evenly over the XCDs (or over xcds=<d>.<d>..).
Differences to the B200 sets: n values are 152..304; the l1x rows put n CUs on fewer XCDs; light work L/W uses a 2 MB set
(L2 is 4 MB per XCD) and N/X a 64 MB set (in the 256 MB Infinity Cache), so the GEMV rows have three levels (W, X, V/U)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'harness'))
from configs import rounds, PAIR, LX, L10, D   # noqa: E402

N = 304


# smoke: one launch per feature, 1 round. Checks the build, the placement, the probe and every light kind.
def amd_smoke(seed):
    it = [PAIR(f'name=sm_h n={N} pat=G50,H100,G300 gap=dense')]
    it += [f'name=sm_x X={x} n={N} pat=G50,{x}100,G50 gap=sparse data=urand' for x in 'CFSLNPVWXU']
    it += [f'name=sm_hr hr={hr} n={N} pat=G50,H200,G100 gap=sparse data=urand' for hr in ('all', 'tracer', 'none')]
    it += ['name=sm_n n=152 pat=G50,H100,G200 gap=sparse data=urand', 'name=sm_n n=152 xcds=0.1.2.3 pat=G50,H100,G200 gap=sparse data=urand',
           'name=sm_m mk=152 n=304 pat=G50,M100,G200 gap=sparse data=urand']
    return rounds(it, 1, seed)


# P1: one burst of T ms after reset, then 1 s of gap (clock and ruler speed after the burst).
def amd_p1(seed):
    it = []
    for T in (20, 50, 100, 200, 500):
        for gp in ('dense', 'sparse'): it.append(PAIR(f'name=p1 T={T} n={N} pat=G50,H{T},G1000 gap={gp}'))
    for T in (100, 500): it.append(PAIR(f'name=p1 T={T} n=152 pat=G50,H{T},G1000 gap=sparse'))
    return rounds(it, 4, seed)


# L1: one 500 ms burst after reset at n = 152..304 CUs spread over all XCDs; l1x: 152 CUs on 4 XCDs (38 each).
def amd_l1(seed):
    it = [PAIR(f'name=l1 n={n} T=500 pat=G50,H500,G500 gap=sparse') for n in (152, 176, 200, 224, 248, 272, 304)]
    it.append(PAIR('name=l1x n=152 xcds=0.1.2.3 T=500 pat=G50,H500,G500 gap=sparse'))
    return rounds(it, 4, seed)


# L3: A = 500 ms, gap g filled with light work X, then a 20 ms test burst B. l3x = X alone after reset, then B.
LIGHT = {'idle': ('G', ''), 'copy': ('C', ''), 'ffma': ('F', ''), 'med152': ('M', ' mk=152')}
def amd_l3(seed):
    it = []
    for x, (k, extra) in LIGHT.items():
        for g in (20, 50, 100, 200, 500):
            it.append(f'name=l3 X={x} A=500 g={g} n={N} pat=G50,H500,{k}{g},H20,G300 gap=sparse data=urand{extra}')
        if x != 'idle': it.append(f'name=l3x X={x} A=0 g=200 n={N} pat=G50,{k}200,H20,G300 gap=sparse data=urand{extra}')
    it.append(f'name=l3ref X=none A=0 g=-1 n={N} pat=G50,H20,G300 gap=sparse data=urand')
    return rounds(it, 3, seed)


# GV: GEMV for 200 ms (20 windows of 10 ms) after a 100 ms burst (urand / zero) or after reset (B=0), at three levels:
# W = 2 MB W (L2), X = 64 MB W (Infinity Cache), V = 8 GB W (HBM, global row order), U = 8 GB W with CU-owned rows.
# gvi = the burst alone (clock in the idle gap after it).
def amd_gv(seed):
    it = []
    for x in ('W', 'X', 'V', 'U'):
        it.append(f'name=gv X={x} B=0 n={N} pat=G50,{L10(x)},G200 gap=quiet data=urand')
        for d in ('urand', 'zero'): it.append(f'name=gv X={x} B=100 n={N} pat=G50,H100,{L10(x)},G200 gap=quiet data={d}')
    for d in ('urand', 'zero'): it.append(f'name=gvi X=- B=100 n={N} pat=G50,H100,G400 gap=quiet data={d}')
    return rounds(it, 4, seed)


# Schedule sets (build/amd/schedule, port of kernel/schedule.cu; results/schedule_*.md on B200). Work is fixed; the schedule is the knob.
# HQ = MFMA wave batches per CU for ~600 ms at 304 CUs with random data. X100 = ~100 ms of light work X per CU on a rested GPU
# (C copy MB r+w, F FMA units, P chase hops, Y / Z / X GEMV MB of W at 8 GB / 2 MB / 64 MB).
# HQ_TRIAL / Q100_TRIAL are the guesses amd_qs ran with (job 585105). HQ / Q100 are measured there, from the pool-mode rows
# (the main sets use pools; quota mode is slower for Z (171 against 97 ms), F (430/370) and P (49/41), with no straggler CUs).
HQ_TRIAL = 1417000
Q100_TRIAL = {'C': 1300.0, 'F': 800000, 'P': 700000, 'Y': 1280.0, 'Z': 3850.0, 'X': 3150.0}
HQ = 1514000
Q100 = {'C': 1280.0, 'F': 216000, 'P': 1700000, 'Y': 1240.0, 'Z': 3960.0, 'X': 1610.0}
POOLI = {'C': 1, 'F': 2, 'P': 3, 'Y': 4, 'Z': 5, 'X': 6}
def qpool(h=0, **x):   # pool=<H>:<C>:<F>:<P>:<Y>:<Z>:<X>
    v = [h, 0, 0, 0, 0, 0, 0]
    for k, q in x.items(): v[POOLI[k]] = q
    return 'pool=' + ':'.join(f'{a:.0f}' if isinstance(a, float) else str(a) for a in v)
# amd_qs: smoke + calibration. Light kinds alone (quota and pool), rate vs CU count, MFMA alone, and one row of each split shape.
def amd_qs(seed):
    it = [f'name=qs arm=H1 hr={hr} pat=Hq{HQ_TRIAL // 6} data=urand' for hr in ('none', 'tracer', 'all')] + [f'name=qs arm=H1 hr=none pat=Hq{HQ_TRIAL // 6} data=zero']
    it += [f'name=qs arm={x}1 X={x} hr=none pat={x}q{Q100_TRIAL[x]} data=urand' for x in Q100_TRIAL]
    it += [f'name=qs arm={x}p X={x} hr=none {qpool(**{x: Q100_TRIAL[x] * N})} pat={x}p data=urand' for x in Q100_TRIAL]
    for n in (152, 248):
        it += [f'name=qs arm={x}n{n} X={x} hr=none {qpool(**{x: Q100_TRIAL[x] * N})} nh={n} pat={x}p patb=G0.001 data=urand' for x in 'FYZ']
        it.append(f'name=qs arm=Hn{n} hr=none {qpool(HQ_TRIAL * N // 6)} nh={n} pat=Hp patb=G0.001 data=urand')
    pl = qpool(HQ_TRIAL * N // 6, F=Q100_TRIAL['F'] * N / 2)
    it += [PAIR(f'name=qs arm=Ap-F X=F hr=none {pl} pat=Hp,Fp'), PAIR(f'name=qs arm=S200-F X=F hr=none {pl} nh=200 pat=Hp,Fp patb=Fp,Hp'),
           PAIR(f'name=qs arm=H4-F X=F hr=none {pl} hx=0.1.2.3 pat=Hp,Fp patb=Fp,Hp'),
           PAIR(f'name=qs arm=S200-Y X=Y hr=none {qpool(HQ_TRIAL * N // 6, Y=Q100_TRIAL["Y"] * N / 2)} nh=200 pat=Hp,Yp patb=Yp,Hp')]
    return rounds(it, 2, seed)



# amd_qk: CU split with a light co-runner X (as qk / qgk / qn on B200). Ap-X = all MFMA then all X (shared pools);
#   S<n>-X = n CUs start on MFMA, 304-n on X, both drain both pools (the split balances itself); n is spread evenly over the XCDs.
#   H4-X = the same with whole XCDs: XCDs 0-3 start on MFMA, 4-7 on X (new on MI300X: amd_l1 showed 4 XCDs run slower than 8).
#   Pools: ~600 ms of MFMA and ~300 ms of X on 304 rested CUs. urand/zero pairs give the cap-attributable part.
QK_POOL = {x: qpool(HQ * N, **{x: 3 * Q100[x] * N}) for x in 'FPCYZX'}
def amd_qk(seed):
    it = []
    for x, pl in QK_POOL.items():
        it.append(PAIR(f'name=qk arm=Ap-{x} X={x} hr=none {pl} pat=Hp,{x}p'))
        for n in (152, 200, 248): it.append(PAIR(f'name=qk arm=S{n}-{x} X={x} hr=none {pl} nh={n} pat=Hp,{x}p patb={x}p,Hp'))
        it.append(PAIR(f'name=qk arm=H4-{x} X={x} hr=none {pl} hx=0.1.2.3 pat=Hp,{x}p patb={x}p,Hp'))
    return rounds(it, 5, seed)


# amd_qc: order and time chunking, small controls (as qo / qgo and qt / qgt). amd_p1 / amd_gv show no hangover after a burst
#   on MI300X, so both are expected near zero. O4-HCF / HFC and O4-HYZ / HZY = four ~100 ms MFMA bursts, each followed by
#   ~100 ms of two light kinds in either order. A-X = all MFMA (~600 ms) then all X (~300 ms of pool-mode X); B10-X = the same work
#   in 60 chunks. Quota mode (per-CU work); quota-mode Z / F are slower than the pool rates, so their phases run longer than 100 ms.
def _cyc(n, hb, a, b): return ','.join(f'Hq{hb},{a},{b}' for _ in range(n))
def amd_qc(seed):
    q = {x: f'{x}q{Q100[x]}' for x in Q100}
    arms = {'O4-HCF': _cyc(4, HQ // 6, q['C'], q['F']), 'O4-HFC': _cyc(4, HQ // 6, q['F'], q['C']),
            'O4-HYZ': _cyc(4, HQ // 6, q['Y'], q['Z']), 'O4-HZY': _cyc(4, HQ // 6, q['Z'], q['Y'])}
    for x in 'FZ':
        arms[f'A-{x}'] = f'X={x} pat=Hq{HQ},{x}q{3 * Q100[x]}'
        arms[f'B10-{x}'] = f'X={x} pat=60xHq{HQ // 60}:{x}q{3 * Q100[x] / 60:.2f}'
    return rounds([PAIR(f'name=qc arm={a} hr=none {"" if "pat=" in p else "pat="}{p}') for a, p in arms.items()], 5, seed)


# Phase 2: clock domains (port of the dom2 / cdx sets; build/amd/burst). On MI300X the XCD id is read from the hardware,
#   so no map is inferred; the sets test whether the XCD is the clock domain and how the cap cut spreads over XCDs.
# amd_dom (as dom2): MFMA (M phase, 1.5 s) on one CU (slot 0) of one XCD, or on all 38 CUs of one XCD; the FMA ruler runs on every CU
#   (gap=dense), and cu_win gives the clock of every CU over 300-1450 ms. Zero data (no cap), plus urand for the whole-XCD rows.
DOM_BASE = 'gap=dense n=304 cuwin=300:1450'
def _mper(d, k): return 'mper=' + '.'.join(str(k if i == d else 0) for i in range(8))
def amd_dom(seed):
    it = [f'name=dom arm=idle pat=G1750 {DOM_BASE} data=zero']
    it += [f'name=dom arm=one{d} {_mper(d, 1)} pat=G50,M1500,G200 {DOM_BASE} data=zero' for d in range(8)]
    it += [PAIR(f'name=dom arm=xcd{d} mdom={d} pat=G50,M1500,G200 {DOM_BASE}') for d in range(8)]
    return rounds(it, 2, seed)


# amd_cdx (as cdx): MFMA on all CUs of some XCDs (mdom), the ruler on every CU (gap=dense). Does the cap cut reach the light XCDs?
#   L0 all 8 XCDs, L1 7, L2 6, L4a XCDs 0-3, L4e even XCDs, L4o odd XCDs, B0 one XCD; S228 / S152 = the same CU count as L2 / L4,
#   spread over all XCDs (mk), for concentrated against spread. urand / zero pairs, M phase 1200 ms, 3 rounds.
CDX_ARMS = {'L0': 'mdom=0.1.2.3.4.5.6.7', 'L1': 'mdom=0.1.2.3.4.5.6', 'L2': 'mdom=0.1.2.3.4.5', 'L4a': 'mdom=0.1.2.3',
            'L4e': 'mdom=0.2.4.6', 'L4o': 'mdom=1.3.5.7', 'B0': 'mdom=0', 'S228': 'mk=228', 'S152': 'mk=152'}
CDX_BASE = 'gap=dense n=304 cuwin=400:1250'
def amd_cdx(seed):
    pre = [f'name=cdx arm=idle pat=G1550 {CDX_BASE} data=urand', f'name=cdx arm=H100 pat=H100,G300 {CDX_BASE} data=urand']
    return pre + rounds([PAIR(f'name=cdx arm={a} {m} pat=G50,M1200,G300 {CDX_BASE}') for a, m in CDX_ARMS.items()], 3, seed)

# The ruler FMA on every CU (hr=all, the B200 default) costs 3 % of the MFMA speed on MI300X and lowers the clock by 3 %
# (set amd_smoke: 733 vs 756 TFLOP/s, 1342 vs 1381 MHz), because the ruler wave shares a SIMD with an MFMA wave and adds power.
# The main sets run it on the 8 tracer CUs only (hr=tracer); clock64 is still logged on every CU.
HR = ' hr=tracer'
def _hr(fn): return lambda seed: [l.replace(' round=', HR + ' round=', 1) for l in fn(seed)]
amd_p1, amd_l1, amd_l3, amd_gv = _hr(amd_p1), _hr(amd_l1), _hr(amd_l3), _hr(amd_gv)

SETS = {'amd_smoke': (amd_smoke, 2000), 'amd_p1': (amd_p1, 2010), 'amd_l1': (amd_l1, 2040), 'amd_l3': (amd_l3, 2050), 'amd_gv': (amd_gv, 2060),
        'amd_qs': (amd_qs, 2100), 'amd_qk': (amd_qk, 2110), 'amd_qc': (amd_qc, 2120),
        'amd_dom': (amd_dom, 2200), 'amd_cdx': (amd_cdx, 2210)}

if __name__ == '__main__':
    os.makedirs(D, exist_ok=True)
    for name, (fn, s0) in SETS.items():
        for r in range(4):
            open(f'{D}/{name}_r{r}.txt', 'w').write('\n'.join(fn(s0 + r)) + '\n')
        print(f'{name:11s} {sum(1 for _ in open(f"{D}/{name}_r0.txt")):4d} launches per GPU')
