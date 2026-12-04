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


# The ruler FMA on every CU (hr=all, the B200 default) costs 3 % of the MFMA speed on MI300X and lowers the clock by 3 %
# (set amd_smoke: 733 vs 756 TFLOP/s, 1342 vs 1381 MHz), because the ruler wave shares a SIMD with an MFMA wave and adds power.
# The main sets run it on the 8 tracer CUs only (hr=tracer); clock64 is still logged on every CU.
HR = ' hr=tracer'
def _hr(fn): return lambda seed: [l.replace(' round=', HR + ' round=', 1) for l in fn(seed)]
amd_p1, amd_l1, amd_l3, amd_gv = _hr(amd_p1), _hr(amd_l1), _hr(amd_l3), _hr(amd_gv)

SETS = {'amd_smoke': (amd_smoke, 2000), 'amd_p1': (amd_p1, 2010), 'amd_l1': (amd_l1, 2040), 'amd_l3': (amd_l3, 2050), 'amd_gv': (amd_gv, 2060)}

if __name__ == '__main__':
    os.makedirs(D, exist_ok=True)
    for name, (fn, s0) in SETS.items():
        for r in range(4):
            open(f'{D}/{name}_r{r}.txt', 'w').write('\n'.join(fn(s0 + r)) + '\n')
        print(f'{name:11s} {sum(1 for _ in open(f"{D}/{name}_r0.txt")):4d} launches per GPU')
