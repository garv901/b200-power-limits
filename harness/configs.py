"""Config sets for build/burst (build/schedule for the q* sets, build/ridge/ridge for the ridge_* sets): python3 harness/configs.py -> cfg/<set>_r<rank>.txt (one file per GPU: rank 0..7 for the dom*, cd*, qo, qk, qcs, qn, qg*, qr* and rep sets, else 0..3).

Each line is one launch (key=val). The burst kernel idles reset_s = 2 s before each launch and drops the row if NVML 0x4 is set.
The ridge_* sets are different: build/ridge/ridge idles pre_idle_ms = 300 ms before each launch and keeps all rows
(also the rows with 0x4; the row has share4).
Pairs (data=urand, data=zero) stay adjacent. Rounds alternate order (ABAB): odd rounds reverse the item order and the order
inside each pair. A seed per (set, rank) also shuffles the items inside each round. The seeds reproduce the runs in results/.
A seed only orders the rows of its own set, so two sets may share seed values (the below* sets 500-550 share them with the
fp8 sets of PR #3); the value of a set that already ran is never changed."""
import os, random

D = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'cfg')
PAIR = lambda base: (f'{base} data=urand', f'{base} data=zero')


def rounds(items, nr, seed):
    out = []
    for r in range(nr):
        seq = list(items); random.Random(seed * 100 + r).shuffle(seq)
        if r % 2: seq = list(reversed(seq))
        for it in seq:
            g = it if isinstance(it, tuple) else (it,)
            if r % 2: g = tuple(reversed(g))
            out += [f'{x} round={r} ev={r}' for x in g]
    return out


# P1: one burst of T ms after reset, then 1 s of gap (clock and ruler speed after the burst).
def p1(seed):
    it = []
    for T in (20, 50, 100, 200, 500):
        for gp in ('dense', 'sparse'): it.append(PAIR(f'name=p1 T={T} n=148 pat=G50,H{T},G1000 gap={gp}'))
    for T in (100, 500): it.append(PAIR(f'name=p1 T={T} n=148 pat=G50,H{T},G1000 gap=quiet'))
    for T in (100, 500):
        for gp in ('dense', 'sparse'): it.append(PAIR(f'name=p1 T={T} n=112 pat=G50,H{T},G1000 gap={gp}'))
    return rounds(it, 6, seed)


# P2: burst A, idle gap g, then a 20 ms test burst B; p2ref = B after reset.
def p2(seed):
    it = []
    for A in (100, 500):
        for g in (20, 50, 100, 200, 500, 1000):
            base = f'name=p2 A={A} g={g} pat=G50,H{A},G{g},H20,G300 gap=sparse'
            it.append(PAIR(base) if (A == 500 and g in (20, 200)) else f'{base} data=urand')
    it.append('name=p2ref A=0 g=-1 pat=G50,H20,G300 gap=sparse data=urand')
    return rounds(it, 6, seed)


# P3: 10 % duty cycle at four burst lengths (1, 10, 100, 500 ms on).
def p3(seed):
    it = []
    for on, off, dur in ((1, 9, 5000), (10, 90, 5000), (100, 900, 5000), (500, 4500, 10000)):
        it.append(PAIR(f'name=p3 on={on} off={off} pat=G50,{dur // (on + off)}xH{on}:G{off},G100 gap=sparse'))
    return rounds(it, 2, seed)


# L1: one 500 ms burst after reset at n = 96..148 SMs.
def l1(seed):
    return rounds([PAIR(f'name=l1 n={n} T=500 pat=G50,H500,G500 gap=sparse') for n in (96, 104, 112, 120, 128, 136, 148)], 6, seed)


# L3: A = 500 ms, gap g filled with light work X, then a 20 ms test burst B. l3x = X alone after reset, then B.
LIGHT = {'idle': ('G', ''), 'copy': ('C', ''), 'ffma': ('F', ''), 'med64': ('M', ' mk=64'), 'med88': ('M', ' mk=88')}
def l3(seed):
    it = []
    for x, (k, extra) in LIGHT.items():
        for g in (20, 50, 100, 200, 500):
            it.append(f'name=l3 X={x} A=500 g={g} pat=G50,H500,{k}{g},H20,G300 gap=sparse data=urand{extra}')
        if x != 'idle': it.append(f'name=l3x X={x} A=0 g=200 pat=G50,{k}200,H20,G300 gap=sparse data=urand{extra}')
    it.append('name=l3ref X=none A=0 g=-1 pat=G50,H20,G300 gap=sparse data=urand')
    return rounds(it, 6, seed)


# rul: ruler FFMA on all SMs (hr=all, as in every other set) vs on the 8 tracer SMs only; 10 ms slices give an MMA-only speed trace.
def rul(seed):
    it = []
    for hr in ('all', 'tracer'):
        for T in (100, 500):
            it.append(PAIR(f'name=rul hr={hr} T={T} sliced=1 n=148 pat=G50,{",".join(["H10"] * (T // 10))},G500 gap=sparse'))
        it.append(PAIR(f'name=rul hr={hr} T=500 sliced=0 n=148 pat=G50,H500,G500 gap=sparse'))
    return rounds(it, 6, seed)


# wa: W1 burst power per n (25 x [20 ms burst, 180 ms gap]) + idle control; W4 one 500 ms burst at more n; W4long one 2.5 s burst.
def wa(seed):
    it = [PAIR(f'name=w1 n={n} pat=G50,25xH20:G180,G100 gap=sparse') for n in (96, 100, 104, 108, 112, 120, 128, 132, 136, 148)]
    it.append('name=w1idle n=148 pat=G5150 gap=sparse data=zero')
    it += [PAIR(f'name=w4 n={n} T=500 pat=G50,H500,G500 gap=sparse') for n in (100, 108, 130, 132, 134)]
    it.append(PAIR('name=w4long n=148 T=2500 pat=G50,H2500,G500 gap=sparse'))
    return rounds(it, 3, seed)


# wb: W2 light work (F = FFMA, C = copy) right after a burst of T ms, and alone (w2x); W3a 10 ms burst after A = 500 ms and
# idle gap g = 1..50 ms; W3b 10 ms all-SM steps on top of medium MMA on mk SMs.
def wb(seed):
    it = []
    for x in ('F', 'C'):
        xs = f'{x}20,G0.001,{x}30,G0.001,{x}50,G0.001,{x}100'   # 1 us gaps keep the four light sub-phases separate
        for T in (10, 20, 30, 500): it.append(PAIR(f'name=w2 X={x} T={T} n=148 pat=G50,H{T},{xs},G200 gap=sparse'))
        it.append(f'name=w2x X={x} T=0 n=148 pat=G50,{xs},G200 gap=sparse data=urand')
    for g in (1, 2, 5, 10, 20, 50): it.append(f'name=w3a g={g} n=148 pat=G50,H500,G{g},H10,G300 gap=sparse data=urand')
    it.append('name=w3aref g=-1 n=148 pat=G50,H10,G300 gap=sparse data=urand')
    it.append('name=w3a g=5 n=148 pat=G50,H500,G5,H10,G300 gap=sparse data=zero')
    for mk in (96, 112):
        it.append(PAIR(f'name=w3b mk={mk} step=1 n=148 pat=G50,M300,{",".join(["H10,M90"] * 5)},G300 gap=sparse'))
        it.append(PAIR(f'name=w3b mk={mk} step=0 n=148 pat=G50,M800,G300 gap=sparse'))
    it.append(PAIR('name=w3b mk=0 step=1 n=148 pat=G50,G300,5xH10:G90,G300 gap=sparse'))
    return rounds(it, 4, seed)


# e1s: one 1.2 s burst after reset at n = 104..148 (does anything change after the ~400 ms second step, and does it depend on n?).
def e1s(seed):
    return rounds([PAIR(f'name=e1s n={n} T=1200 pat=G50,H1200,G500 gap=sparse') for n in (104, 112, 120, 136, 148)], 3, seed)


# ---------------- ablations (jobs 24633-24636, 24672, 24801-24803). n values are multiples of 8 (green contexts round up).
WIN3 = 'nomerge=1 pat=G50,H40,H360,H800,G300'     # one 1.2 s burst, MMA counted per window 0-40 / 40-400 / 400-1200 ms
LX = lambda x: f'{x}20,G0.001,{x}30,G0.001,{x}50'   # light work in windows 0-20 / 20-50 / 50-100 ms (1 us gaps keep them apart)

# G0: probe overhead. (a) ruler mode only: hr = all / tracer / none. (b) tracer FFMA in the gap beside light work: gap = sparse / quiet.
# (c) ring sampling interval at hr=none.
def g0(seed):
    it = [PAIR(f'name=g0a hr={hr} n={n} {WIN3} gap=sparse') for n in (148, 112) for hr in ('all', 'tracer', 'none')]
    it += [f'name=g0b X={x} gap={gp} n=148 pat=G50,H500,{LX(x)},G200 data=urand' for x in ('S', 'L', 'C') for gp in ('sparse', 'quiet')]
    it += [f'name=g0c ring_us={ru} hr=none n=148 pat=G50,H500,G300 gap=sparse data=urand' for ru in (50, 500)]
    return rounds(it, 4, seed)

# G1 k: kappa per window. Knob: n.
def k(seed):
    return rounds([PAIR(f'name=k n={n} {WIN3} gap=sparse') for n in (96, 104, 112, 120, 128, 136, 144, 148)], 4, seed)

# G2a: single burst of T ms, then 150 ms traced idle (t2a) or FFMA on all SMs (t2f). Knob: T. G2b: 10 x (H30, gap g). Knob: g.
def t2(seed):
    it = []
    for n in (148, 112):
        for T in (20, 25, 30, 35, 40, 45, 50, 60, 100):
            it.append(PAIR(f'name=t2a n={n} T={T} pat=G50,H{T},G150 gap=sparse'))
            it.append(f'name=t2f n={n} T={T} pat=G50,H{T},F150 gap=sparse data=urand')
        it.append(f'name=t2fref n={n} T=0 pat=G50,F150 gap=sparse data=urand')
    for g in (5, 10, 20, 50): it.append(PAIR(f'name=t2b g={g} n=148 pat=G50,10xH30:G{g},G300 gap=sparse'))
    it.append(PAIR('name=t2b g=0 n=148 pat=G50,H300,G300 gap=sparse'))
    return rounds(it, 4, seed)

# G3: s-model sweep. Burst B ms (the knob: it sets the clock), then 100 ms of one light kind on all SMs; B=0 = rested reference;
# zero-data burst = no clock cut (control). gap=quiet: no probe FFMA beside the light work (clock from clock64 in the ring).
def s3(seed):
    it = []
    for x in ('F', 'S', 'T', 'L', 'P', 'C'):
        for B in (500, 100, 30): it.append(f'name=s3 X={x} B={B} n=148 pat=G50,H{B},{LX(x)},G200 gap=quiet data=urand')
        it.append(f'name=s3 X={x} B=500 n=148 pat=G50,H500,{LX(x)},G200 gap=quiet data=zero')
        it.append(f'name=s3 X={x} B=0 n=148 pat=G50,{LX(x)},G200 gap=quiet data=urand')
    return rounds(it, 4, seed)

# G4 (build/schedule): fixed work, schedule is the knob. HQ = MMA batches per SM (~600 ms at 1852 MHz), CQ = copy MB per SM (~300 ms rested).
# Calibrate HQ and CQ in the smoke job before job B. hr=none: no probe (clock from clock64 at phase edges); hr=all arms = G0 cross-check.
HQ, CQ = 135600, 11350
def q4(seed):
    arms = {'A': f'Hq{HQ},Cq{CQ}', 'B40': f'15xHq{HQ // 15}:Cq{CQ / 15:.3f}', 'B20': f'30xHq{HQ // 30}:Cq{CQ / 30:.3f}',
            'B80': f'8xHq{HQ // 8}:Cq{CQ / 8:.3f}', 'D40': f'15xHq{HQ // 15}:G20,Cq{CQ}'}
    it = [PAIR(f'name=q4 arm={a} hr=none pat={p}') for a, p in arms.items()]
    it += [PAIR(f'name=q4 arm={a} hr=all pat={arms[a]}') for a in ('A', 'B40')]
    return rounds(it, 6, seed)

# Scheduling trade-off (build/schedule, follow-up to G4). Same total work as G4: POOL = HQ x 148 MMA batches and CQ x 148 MB copy.
# qd: why are chunked copies slow even with zero data? Copy work fixed (15 chunks of CQ/15), knob = what sits between the chunks:
#   nothing (G0.001), idle 1 / 5 / 20 ms, MMA for ~5 / ~20 ms. Reference C1 = one long copy.
#   Prediction (written before the run): extra time per chunk grows with the gap length (memory side slows when idle),
#   near 0 for G0.001; MMA gaps act like idle gaps of the same length.
# qt: schedules of the same pooled work. Knob = schedule. A/Ap = all heavy then all copy (per-SM quota / shared pool),
#   Ac = copy first, B10/B20 = 60/30 chunks of (~10/~20 ms heavy, copy), S<n> = n SMs start on heavy, 148-n on copy,
#   both drain the shared pools (so the split balances itself). n is exact (block groups, no green-context rounding).
#   Prediction: S arms beat A with urand AND zero (overlap, not a cap effect); best n in 112-136; cap-attributable part
#   (urand gain / zero gain) small; B10 not better than B20 (copy gaps do not reset the limiter, G4); Ac within 1 % of A.
POOL = f'pool={HQ * 148}:{CQ * 148}'
def qd(seed):
    c = f'{CQ / 15:.3f}'
    arms = {'C1': f'Cq{CQ}', 'CG0': f'15xCq{c}:G0.001', 'CG1': f'15xCq{c}:G1', 'CG5': f'15xCq{c}:G5', 'CG20': f'15xCq{c}:G20',
            'CH5': f'15xCq{c}:Hq{HQ // 120}', 'CH20': f'15xCq{c}:Hq{HQ // 30}'}
    return rounds([PAIR(f'name=qd arm={a} hr=none pat={p}') for a, p in arms.items()], 5, seed)
def qt(seed):
    arms = {'A': f'pat=Hq{HQ},Cq{CQ}', 'Ap': f'{POOL} pat=Hp,Cp', 'Ac': f'{POOL} pat=Cp,Hp',
            'B10': f'pat=60xHq{HQ // 60}:Cq{CQ / 60:.3f}', 'B20': f'pat=30xHq{HQ // 30}:Cq{CQ / 30:.3f}'}
    for n in (96, 112, 128, 136, 144): arms[f'S{n}'] = f'{POOL} nh={n} pat=Hp,Cp patb=Cp,Hp'
    return rounds([PAIR(f'name=qt arm={a} hr=none {p}') for a, p in arms.items()], 5, seed)
def qz(seed):
    return rounds([PAIR(f'name=qz arm=Ap hr=none pool={HQ * 148 // 6}:{CQ * 148 // 6} pat=Hp,Cp'),
                   PAIR(f'name=qz arm=S128 hr=none pool={HQ * 148 // 6}:{CQ * 148 // 6} nh=128 pat=Hp,Cp patb=Cp,Hp'),
                   PAIR(f'name=qz arm=A hr=none pat=Hq{HQ // 6},Cq{CQ / 6:.3f}'), PAIR(f'name=qz arm=CG5 hr=none pat=5xCq{CQ / 15:.3f}:G5')], 1, seed)


# Clock levers (build/schedule, results/schedule_light_corunner.md). Knob = schedule of the same work; urand/zero pairs.
# Light quotas of ~100 ms on a rested GPU: C100 (copy MB per SM), F100 (FFMA units per SM), P100 (chase hops per SM).
# F100 / P100 come from the smoke job qcs (calibration). X pools for qk = ~300 ms of X on 148 rested SMs.
# qo: order after a burst. HCF = copy in the slow ~100 ms after the burst, FFMA after; HFC = FFMA in the slow time.
#   O1 = one ~500 ms burst; O4 = four ~100 ms bursts; HPF / HFP = chase (s 0.60) in place of copy (dose check).
# qk: SM split with a co-runner X in {P chase, F FFMA, C copy}: Ap-X sequential, S112-X / S128-X split, shared pools.
# Predictions (reference only, written before the run; do not let them steer the analysis):
#   Q1 O1 HCF beats HFC by ~6 ms (~0.8 %), possibly below the 1 % claim limit. Q2 O4 HCF beats HFC by 1-3 % (urand), < 0.3 % (zero).
#   Q3 O4 HPF gain over HFP ~ half the O4 HCF gain. Q4 S112-P cap-attributable part > +1 % on all boards.
#   Q5 S112-F cap part below S112-P. Q6 S112-C cap part negative, as qt (-2.7 to -3.7 %).
C100, F100, P100 = 4819.0, 524500, 1336000   # ~100 ms each on a rested GPU (qcs, job 24801: Cq3783 78.5 ms, Fq600000 114.4 ms, Pq1200000 89.8 ms)
def _cyc(n, hb, a, b): return ','.join(f'Hq{hb},{a},{b}' for _ in range(n))
def qo(seed):
    Cs, Fs, Ps = f'Cq{C100}', f'Fq{F100}', f'Pq{P100}'
    arms = {'O1-HCF': _cyc(1, HQ * 5 // 6, Cs, Fs), 'O1-HFC': _cyc(1, HQ * 5 // 6, Fs, Cs),
            'O4-HCF': _cyc(4, HQ // 6, Cs, Fs), 'O4-HFC': _cyc(4, HQ // 6, Fs, Cs),
            'O4-HPF': _cyc(4, HQ // 6, Ps, Fs), 'O4-HFP': _cyc(4, HQ // 6, Fs, Ps)}
    return rounds([PAIR(f'name=qo arm={a} hr=none pat={p}') for a, p in arms.items()], 5, seed)
QK_POOL = {'P': f'pool={HQ * 148}:0:0:{3 * P100 * 148}', 'F': f'pool={HQ * 148}:0:{3 * F100 * 148}:0', 'C': POOL}
def qk(seed):
    it = []
    for x, pl in QK_POOL.items():
        it.append(PAIR(f'name=qk arm=Ap-{x} X={x} hr=none {pl} pat=Hp,{x}p'))
        for n in (112, 128): it.append(PAIR(f'name=qk arm=S{n}-{x} X={x} hr=none {pl} nh={n} pat=Hp,{x}p patb={x}p,Hp'))
    return rounds(it, 5, seed)
def qn(seed):   # follow-up to qk (user request): n = 96, with Ap-X and S112-X again in the same job as references
    it = []
    for x, pl in QK_POOL.items():
        it.append(PAIR(f'name=qn arm=Ap-{x} X={x} hr=none {pl} pat=Hp,{x}p'))
        for n in (96, 112): it.append(PAIR(f'name=qn arm=S{n}-{x} X={x} hr=none {pl} nh={n} pat=Hp,{x}p patb={x}p,Hp'))
    return rounds(it, 5, seed)
def qcs(seed):   # smoke + calibration: light kinds alone (trial quotas), pool checks vs qt, one arm of qo and qk
    it = [PAIR(f'name=qcs arm=F1 hr=none pat=Fq{F100}'), PAIR(f'name=qcs arm=P1 hr=none pat=Pq{P100}'), PAIR(f'name=qcs arm=C1 hr=none pat=Cq{C100}'),
          PAIR(f'name=qcs arm=Ap hr=none {POOL} pat=Hp,Cp'), PAIR(f'name=qcs arm=S112 hr=none {POOL} nh=112 pat=Hp,Cp patb=Cp,Hp'),
          PAIR(f'name=qcs arm=O4-HCF hr=none pat={_cyc(4, HQ // 6, f"Cq{C100}", f"Fq{F100}")}'),
          PAIR(f'name=qcs arm=S112-P hr=none {QK_POOL["P"]} nh=112 pat=Hp,Pp patb=Pp,Hp'),
          PAIR(f'name=qcs arm=Ap-F hr=none {QK_POOL["F"]} pat=Hp,Fp')]
    return rounds(it, 1, seed)

# GEMV as the light work in the schedule tests (build/schedule kinds Yq/Zq/Yp/Zp, results/schedule_gemv.md).
# Y = 8 GB W in HBM (memory-bound), Z = 32 MB W in L2 (clock-bound); both TMA-fed as burst.cu kinds Y/Z. Quotas in MB of W per SM.
# Y100 / Z100 = ~100 ms per SM on a rested GPU. qgs (job 25762) ran with the trial values 4800 / 8500 (from the burst.cu rates);
# Yq4800 took 99.6 ms; Zq8500 took 114.2 ms after the quota fix (test row, board C3), so Z100 = 7440.
Y100T, Z100T = 4800.0, 8500.0   # trial values: qgs only (keeps its cfg as it ran)
Y100, Z100 = 4800.0, 7440.0
def _gp(y=0, z=0): return f'pool=0:0:0:0:{y}:{z}'
def qgs(seed):   # smoke + calibration (1 GPU pair): GEMV alone (rates), GEMV rate vs SM count (pool on n SMs, the rest idle), pool checks
    it = [f'name=qgs arm=Y1 hr=none pat=Yq{Y100T} data=urand', f'name=qgs arm=Z1 hr=none pat=Zq{Z100T} data=urand',
          f'name=qgs arm=Y3 hr=none pat=Yq{Y100T / 3:.1f},Yq{Y100T / 3:.1f},Yq{Y100T / 3:.1f} data=urand',
          f'name=qgs arm=Yp hr=none {_gp(y=Y100T * 148)} pat=Yp data=urand', f'name=qgs arm=Zp hr=none {_gp(z=Z100T * 148)} pat=Zp data=urand']
    for n in (16, 24, 36, 52, 64, 96):
        it += [f'name=qgs arm=Yn{n} hr=none {_gp(y=Y100T * 148)} nh={n} pat=Yp patb=G0.001 data=urand',
               f'name=qgs arm=Zn{n} hr=none {_gp(z=Z100T * 148)} nh={n} pat=Zp patb=G0.001 data=urand']
    it += [PAIR(f'name=qgs arm=Ap-Y hr=none pool={HQ * 148 // 6}:0:0:0:{Y100T * 148 / 2}:0 pat=Hp,Yp'),
           PAIR(f'name=qgs arm=S112-Z hr=none pool={HQ * 148 // 6}:0:0:0:0:{Z100T * 148 / 2} nh=112 pat=Hp,Zp patb=Zp,Hp'),
           PAIR(f'name=qgs arm=O1-HYZ hr=none pat=Hq{HQ // 6},Yq{Y100T},Zq{Z100T}')]
    return rounds(it, 2, seed)
# Reuse sweep (plans/gemv_reuse_sweep.md): Y kinds with rk=<k> rw=<MB> read W as windows of rw MB, each window rk times, then
# the next one (k = 1 is a stream like Y, large k is L2-resident like Z). Pools in MB of W used (k passes count k times).
# qrs: smoke + calibration on a rested GPU: rate vs k (148 SMs), window size at k = 64 (where it stops fitting in L2),
#   rate vs SM count for k = 1, 4, 16, a quota-mode check, and one MMA split row per data kind to exercise the path.
def qrs(seed):
    P = _gp(y=Y100 * 148)
    it = [f'name=qrs arm=Yp hr=none {P} pat=Yp data=urand', f'name=qrs arm=Zp hr=none {_gp(z=Z100 * 148)} pat=Zp data=urand']
    it += [f'name=qrs arm=R{k} hr=none {P} rk={k} rw=32 pat=Yp data=urand' for k in (1, 2, 4, 8, 16, 64)]
    it += [f'name=qrs arm=R64w{w} hr=none {P} rk=64 rw={w} pat=Yp data=urand' for w in (8, 16, 64, 96, 128, 192)]
    it += [f'name=qrs arm=R{k}n{n} hr=none {P} rk={k} rw=32 nh={n} pat=Yp patb=G0.001 data=urand' for k in (1, 4, 16) for n in (52, 84)]
    it += [f'name=qrs arm=Rq{k} hr=none rk={k} rw=32 pat=Yq{Y100} data=urand' for k in (4, 16)]
    it += [PAIR(f'name=qrs arm=S96-R16 hr=none pool={HQ * 148 // 6}:0:0:0:{Y100 * 148 / 2}:0 rk=16 rw=32 nh=96 pat=Hp,Yp patb=Yp,Hp')]
    return rounds(it, 2, seed)
# qrk: SM split with a reuse-k GEMV co-runner, as qgk (Ap-Rk sequential, S64/S96 split, shared pools of ~300 ms of Rk on 148 rested SMs).
#   R100[k] = MB per SM for ~100 ms, scaled from Y100 by the qrs rate (job 25987: k = 1 7.55, 2 10.92, 4 11.44, 8 11.55, 16 11.61, 64 11.65 TB/s; 3 interpolated).
#   End points in the same job: plain Yp and Zp (Ap, S96), as qgk.
# qrt: time-chunking with Rk (quota mode, each CTA its slice of each window), as qgt: A (all MMA, then all Rk) and B10 (60 x 10 ms MMA, Rk between).
# Predictions (reference only, written before the run): the cap part goes from about -8 % (k = 1) to about +6 % (k = 64); it crosses zero
#   later than the rate does (k > 2), because HBM traffic (power) falls only as 1/k.
QR_RATE = {1: 7.55, 2: 10.92, 3: 11.25, 4: 11.44, 8: 11.55, 16: 11.61, 64: 11.65}
R100 = {k: Y100 * v / 7.55 for k, v in QR_RATE.items()}
def qrk(seed):
    it = []
    for k in (1, 2, 3, 4, 8, 16, 64):
        pl = f'pool={HQ * 148}:0:0:0:{3 * R100[k] * 148:.0f}:0 rk={k} rw=32'
        it.append(PAIR(f'name=qrk arm=Ap-R{k} X=R{k} hr=none {pl} pat=Hp,Yp'))
        for n in (64, 96): it.append(PAIR(f'name=qrk arm=S{n}-R{k} X=R{k} hr=none {pl} nh={n} pat=Hp,Yp patb=Yp,Hp'))
    for x, pl in QGK_POOL.items():
        it.append(PAIR(f'name=qrk arm=Ap-{x} X={x} hr=none {pl} pat=Hp,{x}p'))
        it.append(PAIR(f'name=qrk arm=S96-{x} X={x} hr=none {pl} nh=96 pat=Hp,{x}p patb={x}p,Hp'))
    return rounds(it, 5, seed)
def qrt(seed):
    it = []
    for k in (1, 4, 16):
        q = 3 * R100[k]
        it.append(PAIR(f'name=qrt arm=A-R{k} X=R{k} hr=none rk={k} rw=32 pat=Hq{HQ},Yq{q:.1f}'))
        it.append(PAIR(f'name=qrt arm=B10-R{k} X=R{k} hr=none rk={k} rw=32 pat=60xHq{HQ // 60}:Yq{q / 60:.2f}'))
    return rounds(it, 5, seed)
# qgo (E1): order after a burst, as qo. HYZ = HBM GEMV in the slow ~100 ms after the burst, L2 GEMV after it; HZY = the other order.
#   O1 = one ~500 ms burst, O4 = four ~100 ms bursts. HGZ = 100 ms idle in the slot, then Z (Z after a recovered clock).
# qgy (E2): how much Y goes into the slot. Each of 4 cycles: H (~100 ms), Y for a ms, Z100, Y for 200 - a ms (Y work per cycle fixed).
#   a = 0 is HZY with 200 ms of Y, a = 200 is HYZ.
# qgk (E3): SM split with a GEMV co-runner, as qk/qn: Ap-X sequential, S<n>-X split, shared pools (~300 ms of X on 148 rested SMs).
#   F controls (Ap-F, S96-F) replicate qn in the same job.
# qgt (E4): restart cost of the TMA GEMV (qd shape: 15 Y chunks with nothing / idle / MMA between) and time-chunking (qt shape: A, B10, B20).
# Predictions (reference only, written before the run): E1 HYZ beats HZY by more than qo did, unless Y's hold on the cap moves the loss
#   onto Z. E3 Y acts like copy (negative cap part), Z like FFMA (positive cap part). E4 the TMA GEMV has no copy-like restart cost.
def qgo(seed):
    Ys, Zs = f'Yq{Y100}', f'Zq{Z100}'
    arms = {'O1-HYZ': _cyc(1, HQ * 5 // 6, Ys, Zs), 'O1-HZY': _cyc(1, HQ * 5 // 6, Zs, Ys),
            'O4-HYZ': _cyc(4, HQ // 6, Ys, Zs), 'O4-HZY': _cyc(4, HQ // 6, Zs, Ys), 'O4-HGZ': _cyc(4, HQ // 6, 'G100', Zs)}
    return rounds([PAIR(f'name=qgo arm={a} hr=none pat={p}') for a, p in arms.items()], 5, seed)
def qgy(seed):
    def cyc(a):
        y0, y1 = Y100 * a / 100, Y100 * (200 - a) / 100
        return ','.join(f'Hq{HQ // 6},' + ','.join(t for t in ((f'Yq{y0:.1f}' if a else ''), f'Zq{Z100}', (f'Yq{y1:.1f}' if a < 200 else '')) if t) for _ in range(4))
    return rounds([PAIR(f'name=qgy arm=Y{a} hr=none pat={cyc(a)}') for a in (0, 25, 50, 100, 200)], 5, seed)
QGK_POOL = {'Y': f'pool={HQ * 148}:0:0:0:{3 * Y100 * 148}:0', 'Z': f'pool={HQ * 148}:0:0:0:0:{3 * Z100 * 148}'}
def qgk(seed):
    it = []
    for x, pl in QGK_POOL.items():
        it.append(PAIR(f'name=qgk arm=Ap-{x} X={x} hr=none {pl} pat=Hp,{x}p'))
        for n in (64, 80, 96, 112, 128): it.append(PAIR(f'name=qgk arm=S{n}-{x} X={x} hr=none {pl} nh={n} pat=Hp,{x}p patb={x}p,Hp'))
    it.append(PAIR(f'name=qgk arm=Ap-F X=F hr=none {QK_POOL["F"]} pat=Hp,Fp'))
    it.append(PAIR(f'name=qgk arm=S96-F X=F hr=none {QK_POOL["F"]} nh=96 pat=Hp,Fp patb=Fp,Hp'))
    return rounds(it, 5, seed)
def qgt(seed):
    y = f'{2 * Y100 / 15:.2f}'
    arms = {'Y1': f'pat=Yq{2 * Y100}', 'YG0': f'pat=15xYq{y}:G0.001', 'YG1': f'pat=15xYq{y}:G1', 'YG5': f'pat=15xYq{y}:G5', 'YG20': f'pat=15xYq{y}:G20',
            'YH5': f'pat=15xYq{y}:Hq{HQ // 120}', 'YH20': f'pat=15xYq{y}:Hq{HQ // 30}'}
    for x, q in (('Y', 3 * Y100), ('Z', 3 * Z100)):
        arms[f'A-{x}'] = f'X={x} pat=Hq{HQ},{x}q{q}'
        arms[f'B10-{x}'] = f'X={x} pat=60xHq{HQ // 60}:{x}q{q / 60:.2f}'
        arms[f'B20-{x}'] = f'X={x} pat=30xHq{HQ // 30}:{x}q{q / 30:.2f}'
    return rounds([PAIR(f'name=qgt arm={a} hr=none {p}') for a, p in arms.items()], 5, seed)
# A/B of the MMA loop (new build/schedule against build/schedule_ref = kernel/schedule.cu before the GEMV kinds, see Makefile): the same rows in both sets.
def _qgab(): return [PAIR(f'name=qgab arm=Hq hr=none pat=Hq{HQ // 2}'), PAIR(f'name=qgab arm=Ap-F hr=none {QK_POOL["F"]} pat=Hp,Fp'),
                     PAIR(f'name=qgab arm=S112-F hr=none {QK_POOL["F"]} nh=112 pat=Hp,Fp patb=Fp,Hp')]
def qgabA(seed): return rounds(_qgab(), 4, seed)
def qgabB(seed): return rounds(_qgab(), 4, seed)

# Smoke (1 GPU, one round): new light kinds rested (ceilings), hr=none, nomerge windows; schedule-kernel quota phases (small).
def sm(seed):
    it = [f'name=sm X={x} n=148 pat=G50,{x}200,G50 gap=quiet data=urand' for x in ('F', 'S', 'T', 'L', 'P', 'C')]
    it += [PAIR(f'name=sm hr={hr} n=148 {WIN3} gap=sparse') for hr in ('all', 'none')]
    it += [PAIR('name=sm n=104 nomerge=1 pat=G50,H20,H20,H20,G100 gap=sparse')]
    return rounds(it, 1, seed)
def qs(seed):
    return rounds([PAIR(f'name=qs arm=A hr=none pat=Hq{HQ // 6},Cq{CQ / 6:.3f}'), PAIR(f'name=qs arm=B hr=none pat=5xHq{HQ // 30}:Cq{CQ / 30:.3f}'),
                   'name=qs arm=G hr=all pat=Hq2000,G10,Cq100 data=urand'], 1, seed)


# HM: does HBM bandwidth follow the SM clock? (user request; clock locking is not permitted, so the cap is the lever.)
# int: H300 then 10 slices of light kind X (4 ms) each after an H30 burst. urand cuts the SM clock in the slices, zero does not (control).
# rest: the same slices after gaps (no burst at all). long: H1500 then C40 (HBM clock under a long cut). Copy total 40 ms (DRAM-bound part).
# The burst kernel logs NVML_CLOCK_MEM (nv_memmhz) at 1 ms in all rows.
def hm(seed):
    it = []
    for x in ('C', 'F', 'P'):
        it.append(PAIR(f'name=hm arm=int X={x} n=148 pat=G50,H300,10x{x}4:H30,G100 gap=quiet'))
        it.append(f'name=hm arm=rest X={x} n=148 pat=G50,G300,10x{x}4:G30,G100 gap=quiet data=urand')
    it.append(PAIR('name=hm arm=long X=C n=148 pat=G50,H1500,C40,G200 gap=quiet'))
    return rounds(it, 5, seed)


# dom2: every even SM (one per 2-SM pair), so no SM list taken from one board's map; run on every board (ranks 0-7).
def dom2(seed):
    sms = range(0, 148, 2)
    return ['pat=idle dur_s=1.5'] + [f'pat=one:{sm} data=zero dur_s=1.5 name=dom' for sm in sms]

def domx(seed):   # map check before cdx: variant A -> SM 144 and 146 both slow D0; variant B -> 144 slows D3, 146 slows D4
    return ['pat=idle dur_s=1.5'] + [f'pat=one:{sm} data=zero dur_s=1.5 name=dom' for sm in (144, 146)]


# cdx: cross-domain throttle (plans/cross_domain_throttle.md). MMA (M phase) on all SMs of some clock domains, FFMA ruler on every
# SM (gap=dense). Does the cap clock cut reach the light domains? Light domains in the main arms are only D1, D2, D5, D6, D7
# (same SMs on map variants A and B). n=148: full grid, no green-context partition. Each arm is a urand / zero pair.
# Predictions (approved 2026-11-21; a reference only, they must not steer the analysis):
#   P1 start dip (0-1 ms): k = dL/dH near 0 (|k| < 0.3, or |dL| < 20 MHz where |dH| >= 40 MHz): the dip stays in the MMA domains.
#   P2 fast plateau (2-10 ms) and sustained (40-1200 ms): light domains also decrease; c_L(urand) - c_H(urand) < 20 MHz
#      (one clock ceiling for the full chip).
#   P3 L4 (72 SMs, no cap): dL < 10 MHz in all windows.
#   P4 after the M phase: light domains recover at the same time as the MMA domains (differ by less than one post window).
CDX_ARMS = {'L0': 'mdom=0.1.2.3.4.5.6.7', 'L1': 'mdom=0.2.3.4.5.6.7', 'L2a': 'mdom=0.3.4.5.6.7', 'L2b': 'mdom=0.1.2.3.4.7',
            'L2c': 'mdom=0.2.3.4.5.6', 'L3': 'mdom=0.3.4.6.7', 'L4': 'mdom=0.3.4.7', 'S112': 'mk=112', 'B0': 'mdom=0'}
CDX_BASE = 'gap=dense n=148'
def cdx(seed):
    pre = [f'name=cdx arm=idle pat=G1500 {CDX_BASE} data=urand', f'name=cdx arm=H100 pat=H100,G300 {CDX_BASE} data=urand']
    return pre + rounds([PAIR(f'name=cdx arm={a} {m} pat=G50,M1200,G300 {CDX_BASE}') for a, m in CDX_ARMS.items()], 3, seed)
def cds(seed):   # smoke: 1 round, urand only, short M phase
    return rounds([f'name=cds arm={a} {CDX_ARMS[a]} pat=G50,M200,G300 {CDX_BASE} data=urand' for a in ('L0', 'L2a', 'S112')], 1, seed)


# Ridge point: the power cap at the ridge point (results/ridge.md). The ridge_* sets run build/ridge/ridge
# (kernel/ridge/ridge.cu). Arms: naive (a simple MMA issue loop) and opt (the fast loop; the main arm). The other
# arms are the single parts of opt: K, L, C2 and their pairs. dur_s = run length, win_a..win_b = the measured part.
RIDGE_BASE = 'mode=cont dur_s=3.5 win_a=0.4 win_b=0.95 pre_idle_ms=300 n=148'
RIDGE_ARMS = ('naive', 'K', 'L', 'C2', 'KL', 'KC2', 'LC2', 'opt')
def ridge_smoke(seed):   # smoke: naive / opt; I = 768 accounting (must give P); anchors; noload
    it = [PAIR(f'name=ridge_smoke arm={a} I={I} {RIDGE_BASE}') for a in ('naive', 'opt') for I in (128, 256, 320, 512)]
    it += [f'name=ridge_smoke arm={a} I=768 {RIDGE_BASE} data=zero' for a in ('naive', 'opt')]
    it += [f'name=ridge_smoke arm=naive I={I} {RIDGE_BASE} data=zero' for I in (0, 'inf')]
    it += [f'name=ridge_smoke arm={a} I=256 noload=1 {RIDGE_BASE} data=zero' for a in ('naive', 'opt')]
    return rounds(it, 2, seed)
def ridge_arms(seed):   # main: all 8 arms, urand/zero pairs at I = 128-512, n = 148; anchors
    it = [PAIR(f'name=ridge_arms arm={a} I={I} {RIDGE_BASE}') for a in RIDGE_ARMS for I in (128, 192, 256, 320, 384, 512)]
    it += [PAIR(f'name=ridge_arms arm=naive I={I} {RIDGE_BASE}') for I in (0, 'inf')]
    return rounds(it, 2, seed)
def ridge_loop(seed):   # loop alone (noload, k = 1-8 MMAs per tile) for all arms; n = 96 SMs (no power cap) naive / opt
    nb = RIDGE_BASE.replace('dur_s=3.5', 'dur_s=2')
    it = [f'name=ridge_loop arm={a} I={64 * k} noload=1 {nb} data=zero' for a in RIDGE_ARMS for k in (1, 2, 3, 4, 5, 6, 8)]
    n96 = RIDGE_BASE.replace('n=148', 'n=96')
    it += [PAIR(f'name=ridge_loop arm={a} I={I} {n96}') for a in ('naive', 'opt') for I in (128, 192, 256, 320, 384)]
    it += [f'name=ridge_loop arm=naive I={I} {n96} data=zero' for I in (0, 'inf')]
    return rounds(it, 2, seed)
def ridge_high(seed):   # above the ridge: opt at I = 512-2048 and inf (urand/zero pairs), anchors I = 0, n = 148
    it = [PAIR(f'name=ridge_high arm=opt I={I} {RIDGE_BASE}') for I in (512, 640, 768, 1024, 1536, 2048)]
    it += [PAIR(f'name=ridge_high arm=naive I={I} {RIDGE_BASE}') for I in (0, 'inf')]
    return rounds(it, 2, seed)

# Below the ridge (results/ridge_below.md): what limits opt at I = 128-192. Existing rows give a floor of about 440-457
# SM cycles per 16 KB tile at 1016-1847 MHz (n = 96 and 148), also for the TMA-only stream at n = 96.
# below_n (build/ridge/ridge, no code change): SM-count sweep. With zero data there is no cap, so the clock is fixed and n
# sets only the HBM load (and so the HBM latency). Latency-bound ring: cycles per tile fall well below 440 at small n.
# Per-SM throughput limit: flat cycles per tile at small n.
# Predictions (reference only): opt I = 128/192 zero at n <= 96: 430-460 cycles per tile; n = 148: the HBM share (~608).
# naive I = 0 zero at n <= 64: 420-440 cycles. urand rows at n <= 64: no cap (share4 = 0), the same cycles as zero.
BELOW_N = (8, 16, 32, 48, 64, 96, 128, 148)
def below_smoke(seed):   # smoke for below_n: the same build and row shapes at n = 32 and 96
    it = [f'name=below_smoke arm=naive I=0 {RIDGE_BASE.replace("n=148", f"n={n}")} data=zero' for n in (32, 96)]
    it += [f'name=below_smoke arm=opt I=128 {RIDGE_BASE.replace("n=148", f"n={n}")} data={d}' for n in (32, 96) for d in ('zero', 'urand')]
    return rounds(it, 2, seed)
def below_n(seed):
    it = []
    for n in BELOW_N:
        b = RIDGE_BASE.replace('n=148', f'n={n}')
        it += [f'name=below_n arm=naive I=0 {b} data=zero'] + [f'name=below_n arm=opt I={I} {b} data=zero' for I in (128, 192)]
        if n in (32, 64, 96, 148):
            it += [f'name=below_n arm=naive I=0 {b} data=urand'] + [f'name=below_n arm=opt I={I} {b} data=urand' for I in (128, 192)]
    return rounds(it, 2, seed)
# Phase B (build/ridge/producer_variants, kernel/ridge/producer_variants.cu; run.sh maps belowb* to it). pv = producer variant (0 = the
# ridge.cu producer, 1 = PT stop test once per 16 tiles, 2 = PH two 8 KB TMA boxes per slot, 3 = P1D one 1-D 16 KB bulk
# copy). h = heater SMs (MMA only, no HBM), hdata = their smem data. The stream SMs (n) count; the heater does not.
# A/B: below_ab (build/ridge/ridge) and the belowb ab rows (build/ridge/producer_variants, pv = 0, h = 0) have the same keys
# and run on the same boards in the same job. They must agree within 1 % before the other belowb rows are used.
# Predictions (reference only): A/B within 0.5 %. Heater: urand h = 116 lowers the clock to about 1550-1700 MHz; the
# cycles per tile of the n = 32 stream stay within 3 % of h = 0 (the ns per tile rise as 1 / f). zero heater: 1847 MHz,
# the same cycles as h = 0. Producer: PT within 2 % of P0; PH the same or worse; P1D changes the floor the most (sign
# unknown). At n = 148 urand the variants move the rate by the same fraction as their floor change.
# Added after belowb_smoke (job 25133): pv = 4, 5, 6 = D6, D3, D1 (at most 6, 3, 1 loads in flight; ring and MMA side
# unchanged). Predictions (reference only): a throughput floor gives D6 = P0 and D1 = the load latency (about 1500-2000
# cycles, 0.8-1.1 us at 1847 MHz); a latency-bound ring gives D6 = 2 x P0.
BELOWB_AB = [(a, I) for a, I in (('naive', 0), ('opt', 128), ('opt', 192), ('opt', 256), ('opt', 512), ('naive', 'inf'))]
STREAMS = (('naive', 0), ('opt', 128), ('opt', 192))
def below_ab(seed):   # A/B reference rows on build/ridge/ridge
    return rounds([PAIR(f'name=below_ab arm={a} I={I} {RIDGE_BASE}') for a, I in BELOWB_AB], 2, seed)
def belowb_smoke(seed):   # one row of each new feature, 1 round
    b32 = RIDGE_BASE.replace('n=148', 'n=32')
    it = [f'name=belowb_smoke arm=opt I=128 pv={v} {b32} data=zero' for v in (0, 1, 2, 3)]
    it += [f'name=belowb_smoke arm=naive I=0 pv=3 {b32} data=zero']
    it += [f'name=belowb_smoke arm=opt I=128 h=116 hdata={d} {b32} data=zero' for d in ('zero', 'urand')]
    it += [f'name=belowb_smoke arm=naive I=inf {RIDGE_BASE} data=zero', f'name=belowb_smoke arm=opt I=128 {RIDGE_BASE} data=urand']
    return rounds(it, 1, seed)
def belowb(seed):
    it = [PAIR(f'name=belowb_ab arm={a} I={I} {RIDGE_BASE}') for a, I in BELOWB_AB]
    b32 = RIDGE_BASE.replace('n=148', 'n=32')
    for a, I in STREAMS:
        it += [f'name=belowb_heat arm={a} I={I} h=0 {b32} data=zero']
        it += [f'name=belowb_heat arm={a} I={I} h={h} hdata={d} {b32} data=zero' for h in (58, 116) for d in ('zero', 'urand')]
        it += [f'name=belowb_heat arm={a} I={I} h=116 hdata=urand {b32} data=urand']
        it += [f'name=belowb_prod arm={a} I={I} pv={v} {base} data={d}' for v in (0, 1, 2, 3, 4, 5, 6) for base, d in ((b32, 'zero'), (RIDGE_BASE, 'urand'))]
    return rounds(it, 2, seed)
def belowbd_smoke(seed):   # smoke for the D variants (pv = 4-6), 1 round
    b32 = RIDGE_BASE.replace('n=148', 'n=32')
    return rounds([f'name=belowbd_smoke arm={a} I={I} pv={v} {b32} data=zero' for a, I in (('naive', 0), ('opt', 128)) for v in (4, 5, 6)], 1, seed)
# Phase C of results/ridge_below.md (tags ring, ts, box, mp: kernel/ridge/ring_size.cu, tile_timestamps.cu, tma_box.cu, producer_threads.cu).
# run.sh maps set bx<tag>_* to build/ridge/<that name> and bx*_ref* to build/ridge/producer_variants for the A/B rows. Each tag has its own seed range (ring 600-649, ts 650-699,
# box 700-749, mp 750-799; the mp ridge follow-up uses 775-793).
B32 = RIDGE_BASE.replace('n=148', 'n=32')
# --- phase C, tag ring: kernel/ridge/ring_size.cu, results/ridge_below_ring.md ---
# Experiment 'ring' (phase C of results/ridge_below.md): ring-size sweep. build/ridge/ring_size = kernel/ridge/ring_size.cu
# (producer_variants.cu with the ring size S as a template parameter, config key s= in {1, 2, 3, 4, 6, 8, 12}; default 12; pv = 0 only).
# opt needs an even S (C2 pairs slots): for s = 1, 3 the arm is KL (K + L, one commit per tile). KL is also run at s = 2, 4
# (I = 128) as a bridge to the opt rows. Seeds 600-649 (smoke 600, main 610, ref 620; +rank 0..3).
# Conditions: (a) n = 32 zero data, no cap, ~1849/1965 MHz. (b) n = 32 stream urand + h = 116 heater hdata = urand (~1450-1550 MHz).
# (c) n = 148 urand (the power cap; ~1160 MHz for opt I = 128). Rows: naive I = 0 and opt I = 128 in (a), (b), (c); opt I = 192
# only in (c). Names: bxring_a / bxring_b / bxring_c; A/B: bxring_ab (this binary, s = 12) against bxring_ref (set bxring_ref,
# build/ridge/producer_variants, pv = 0), same keys, n = 148, urand and zero.
# Predictions (reference only): cycles per tile = max(T_floor, L / S). T_floor ~430 naive, ~440 opt; L ~ 1300 cycles unloaded
# (700 ns); under load L larger. Knee near S = 3: S = 1 ~ 1300+, S = 2 ~ 650+, S = 3 ~ 440-500, S >= 4 flat at the floor.
# (b) at the lower clock: L in ns is the same, so L in cycles falls ~25 %. (c): flat at ~451 for S >= 6.
SARMS = (1, 2, 3, 4, 6, 8, 12)
BHEAT = 'h=116 hdata=urand'

def _ring_arm(s): return 'opt' if s % 2 == 0 else 'KL'   # arm for opt at ring size s

def _ring_rows(nm, base, data, extra, io):
    it = []
    for s in SARMS:
        it.append(f'name={nm} arm=naive I=0 s={s} {extra}{base} data={data}')
        for I in io:
            it.append(f'name={nm} arm={_ring_arm(s)} I={I} s={s} {extra}{base} data={data}')
    return it

def bxring(seed):
    it = _ring_rows('bxring_a', B32, 'zero', '', (128,))
    it += _ring_rows('bxring_b', B32, 'urand', BHEAT + ' ', (128,))
    it += _ring_rows('bxring_c', RIDGE_BASE, 'urand', '', (128, 192))
    for nm, base, data, extra in (('bxring_a', B32, 'zero', ''), ('bxring_b', B32, 'urand', BHEAT + ' '), ('bxring_c', RIDGE_BASE, 'urand', '')):
        it += [f'name={nm} arm=KL I=128 s={s} {extra}{base} data={data}' for s in (2, 4)]   # bridge rows
    for a, I in (('naive', 0), ('opt', 128), ('opt', 192)):
        it += [PAIR(f'name=bxring_ab arm={a} I={I} s=12 pv=0 {RIDGE_BASE}')]
    return rounds(it, 2, seed)

def bxring_ref(seed):
    return rounds([PAIR(f'name=bxring_ref arm={a} I={I} pv=0 {RIDGE_BASE}') for a, I in (('naive', 0), ('opt', 128), ('opt', 192))], 2, seed)

def bxring_smoke(seed):
    it = [f'name=bxring_smoke arm=naive I=0 s={s} {B32} data=zero' for s in (1, 3, 12)]
    it += [f'name=bxring_smoke arm={_ring_arm(s)} I=128 s={s} {B32} data=zero' for s in (1, 2, 12)]
    it += [f'name=bxring_smoke arm=opt I=128 s=4 {BHEAT} {B32} data=urand', f'name=bxring_smoke arm=opt I=192 s=2 {RIDGE_BASE} data=urand']
    return rounds(it, 1, seed)
# --- phase C, tag ts: kernel/ridge/tile_timestamps.cu, results/ridge_below_ts.md ---
# Experiment ts (phase C of results/ridge_below.md): per-tile timestamps in kernel/ridge/tile_timestamps.cu (build/ridge/tile_timestamps).
# Key ts=0|1. ts = 1 records clock64 at the producer iteration start (c1), after the empty wait (c2), after the TMA issue (c3),
# and at the consumer full-wait return (c4) for 1 tile in 16 (first 4096 samples of the window per block), and the number
# of loads in flight at each sampled issue. Seeds 650-699.
# Rows: arms naive I=0 and opt I=128 (and opt I=192 at n=148 urand); (a) n=32 zero, (b) n=32 + h=116 urand heater (stream zero),
# (c) n=148 urand (cap), (d) n=148 zero (HBM-bound). Each with ts=0 and ts=1 (adjacent pair). bxts_ref = the same ts=0 keys on
# build/ridge/producer_variants (A/B, same job).
# Predictions (reference only; written before the run, they do not steer the analysis):
#  - ts=0 equals producer_variants.cu: SASS of the MMA and producer loops the same; A/B within 1 %; ts=1 costs < 2 % of the rate.
#  - If the floor is a rate limit with a full ring: about 12 loads in flight at n=32, load time (c4 - c2) about 12 x 438 =
#    5300 cycles, producer mostly in the empty wait (c2 - c1 about the whole iteration, issue cost small).
#  - If loads in flight are far below 12 and the producer time is in the issue (c3 - c2), the limit is the issue path.
#  - n=148 zero (HBM bound): load time longer than at n=32 (queueing at HBM), ring full.
def _ts_rows(tag, ts):
    out = []
    for a, I in (('naive', 0), ('opt', 128)):
        k = f'arm={a} I={I}'
        for tail in (f'{B32} data=zero', f'{B32} h=116 hdata=urand data=zero', f'{RIDGE_BASE} data=urand', f'{RIDGE_BASE} data=zero'):
            out.append(tuple(f'name={tag} {k} {tail} ts={t}' for t in ts))
    out.append(tuple(f'name={tag} arm=opt I=192 {RIDGE_BASE} data=urand ts={t}' for t in ts))
    return out
def _ts_extra(tag):   # overhead check: a sparser sampling (1 in 256) at n = 32 zero
    return [tuple(f'name={tag} arm={a} I={I} {B32} data=zero ts={t}' + (' tss=8' if t else '') for t in (0, 1)) for a, I in (('naive', 0), ('opt', 128))]
def bxts_smoke(seed):   # 1 round, a few rows
    it = [g for g in _ts_rows('bxts_smoke', (0, 1))][::2]
    return rounds(it, 1, seed)
def bxts(seed):
    return rounds(_ts_rows('bxts', (0, 1)) + _ts_extra('bxts_s8'), 2, seed)
def bxts_ref(seed):     # reference binary build/ridge/producer_variants (ignores ts), the ts=0 keys
    return rounds([g[:1] for g in _ts_rows('bxts_ref', (0,))], 2, seed)
# --- phase C, tag box: kernel/ridge/tma_box.cu, results/ridge_below_box.md ---
# Phase C "box" (results/ridge_below_box.md; kernel/ridge/tma_box.cu -> build/ridge/tma_box): cost per TMA operation against cost per byte.
# Keys: box=<rows> (TMA box rows 32/64/128/256; 16 KB slots hold 128/box boxes; 256 = one 32 KB slot, ring of 6),
#       pf=1 (L2 prefetch of the same boxes, no bytes into the SM, I = 0 only), mc=1 (cluster pair, box 64, one multicast
#       half-tile per CTA; n even). bxbox_ref rows run build/ridge/producer_variants (pv = 0) with the same keys (A/B in one job).
# Predictions (reference only; written before the runs):
#   Part 1: the previous PH row (box 64) gave +52-63 cycles per tile, so a (cycles per box) is about 60 and b about 370 at
#     n = 32 zero (naive I = 0: 430 at box 128 -> about 490 at box 64, about 610 at box 32 (4 boxes), about 400 at box 256
#     if b holds). The 32 KB box helps only a little per 16 KB (about -30 cycles). opt I = 128/192 follow, +8 cycles.
#     n = 148 urand: the rate follows the floor only partly (the cap sets the clock); box 32 lower, box 256 slightly higher.
#   Part 2: prefetch issue rate is much higher than one box per 430 cycles (about one box per 20-60 cycles), so the floor is
#     in the data path into the SM. Requested bytes at n = 148 may exceed the HBM bandwidth (no back-pressure).
#   Part 3: multicast halves the TMA ops per SM; I expect the floor per SM to fall by about one box cost (about 60 cycles)
#     against box 64 without mc, to about the box 128 level.
#   A/B: my binary at box = 128 within 1 % of the reference on every board (the SASS differs only in constant-bank offsets).
BOXES = (32, 64, 128, 256)
BXARMS = (('naive', 0), ('opt', 128), ('opt', 192))
def bxbox_smoke(seed):
    it = [f'name=bxbox_smoke arm=naive I=0 box={b} {B32} data=zero' for b in (32, 256)]
    it += [f'name=bxbox_smoke arm=opt I=128 box=256 {B32} data=zero', f'name=bxbox_smoke arm=opt I=192 box=256 {B32} data=zero']
    it += [f'name=bxbox_smoke arm=naive I=0 box=128 pf=1 {B32} data=zero', f'name=bxbox_smoke arm=naive I=0 box=64 mc=1 {B32} data=zero',
           f'name=bxbox_smoke arm=opt I=128 box=64 mc=1 {B32} data=zero', f'name=bxbox_smoke arm=naive I=0 box=64 mc=1 {RIDGE_BASE} data=urand',
           f'name=bxbox_smoke arm=naive I=0 box=128 pf=1 {RIDGE_BASE} data=zero']
    return rounds(it, 1, seed)
def bxbox(seed):   # box sweep: n = 32 zero (no cap) and n = 148 urand / zero
    it = [f'name=bxbox arm={a} I={I} box={b} {B32} data=zero' for b in BOXES for a, I in BXARMS]
    it += [PAIR(f'name=bxbox arm={a} I={I} box={b} {RIDGE_BASE}') for b in BOXES for a, I in BXARMS]
    return rounds(it, 2, seed)
def bxbox_pf(seed):   # L2 prefetch issue rate (naive I = 0 only; data does not move into the SM)
    it = [f'name=bxbox_pf arm=naive I=0 box={b} pf=1 {RIDGE_BASE.replace("n=148", f"n={n}")} data=zero' for b in BOXES for n in (8, 32, 148)]
    return rounds(it, 2, seed)
def bxbox_mc(seed):   # multicast pair, box 64 (the non-mc box 64 rows are in bxbox)
    it = [f'name=bxbox_mc arm={a} I={I} box=64 mc=1 {B32} data=zero' for a, I in BXARMS]
    it += [PAIR(f'name=bxbox_mc arm={a} I={I} box=64 mc=1 {RIDGE_BASE}') for a, I in BXARMS]
    return rounds(it, 2, seed)
def bxbox_ref(seed):   # A/B: build/ridge/producer_variants pv = 0 against my binary at box = 128 (same keys, same boards)
    it = [f'name=bxbox_ref arm={a} I={I} box=128 pv=0 {B32} data=zero' for a, I in BXARMS]
    it += [PAIR(f'name=bxbox_ref arm={a} I={I} box=128 pv=0 {RIDGE_BASE}') for a, I in BXARMS]
    return rounds(it, 2, seed)
# --- phase C, tag mp: kernel/ridge/producer_threads.cu, results/ridge_below_mp.md ---
# Experiment 'mp' (phase C of results/ridge_below.md): more than one producer per SM. build/ridge/producer_threads = kernel/ridge/producer_threads.cu
# (producer_variants.cu + np=1|2, ns=<ring slots per CTA>, cps=1|2). Seeds 750-799 (smoke 750, main 760, ref 770; +rank 0..3).
# Variant A (name bxmp_a): np = 2: a second producer thread (thread 64, warp 2) issues the odd tiles; the first the even ones;
#   same 12 slots and barriers. np = 1 is producer_variants.cu. Rows: naive I = 0, opt I = 128 / 192.
# Variant B (name bxmp_b): cps = 2: two CTAs per SM, each its own ring. cps keys use the smid selection (active if smid < n), so
#   every cps row (also cps = 1) has the same SM set. I = 0 (no B tile): ns = 6 per CTA; opt: ns = 4 per CTA (32 KB B + 4 x 16 KB;
#   ns = 6 does not fit twice). Comparisons: cps = 1 at the same ns (same in flight per CTA) and at ns = 12 (naive) / 8 and 12 (opt).
# Seen in the smoke (25149, reference only, not used for the analysis): np = 2 gave 296 (naive) / 258 (opt I = 128) cycles per tile at
#   n = 32 zero, cps = 2 gave 215 (naive), so the rows np = 2 with cps = 2 are added to tell which level is the limit.
# Conditions: n = 32 zero (no cap), n = 148 urand (the cap), n = 148 zero (no cap).
# A/B: bxmp_ab (this binary, defaults: np = 1, no cps key, ns = 12) against bxmp_ref (set bxmp_ref, build/ridge/producer_variants,
#   pv = 0), same keys, n = 148, urand and zero.
# Predictions (reference only): if the floor (about 430 cycles naive / 440 opt per tile) is the single producer's issue loop,
#   np = 2 gives about 220 cycles at n = 32 zero (down to the HBM share at n = 148 zero, 610); if it is in the SM hardware, it
#   stays about 430-440. My guess: the hardware (TMA unit / smem write path), so np = 2 within 5 % of np = 1, and cps = 2 the
#   same per SM. Under the cap (n = 148 urand) the rate changes by less than 2 %.
MP_CONDS = ((B32, 'zero'), (RIDGE_BASE, 'urand'), (RIDGE_BASE, 'zero'))
MP_STREAMS = (('naive', 0), ('opt', 128), ('opt', 192))

def _mp_a():
    return [f'name=bxmp_a arm={a} I={I} np={np} {base} data={d}' for a, I in MP_STREAMS for np in (1, 2) for base, d in MP_CONDS]

def _mp_b():
    it = []
    for base, d in MP_CONDS:
        for cps, ns, np in ((1, 12, 1), (1, 6, 1), (2, 6, 1), (2, 6, 2)):   # np = 2 with cps = 2: both levers together
            it.append(f'name=bxmp_b arm=naive I=0 cps={cps} ns={ns} np={np} {base} data={d}')
        for I in (128, 192):
            for cps, ns, np in ((1, 12, 1), (1, 8, 1), (1, 4, 1), (2, 4, 1), (2, 4, 2)):
                it.append(f'name=bxmp_b arm=opt I={I} cps={cps} ns={ns} np={np} {base} data={d}')
    return it

def _mp_ab(nm): return [PAIR(f'name={nm} arm={a} I={I} {RIDGE_BASE}') for a, I in MP_STREAMS]

def bxmp_smoke(seed):
    it = [f'name=bxmp_smoke arm=naive I=0 np=2 {B32} data=zero', f'name=bxmp_smoke arm=opt I=128 np=2 {B32} data=zero',
          f'name=bxmp_smoke arm=naive I=0 cps=1 ns=6 {B32} data=zero', f'name=bxmp_smoke arm=naive I=0 cps=2 ns=6 {B32} data=zero',
          f'name=bxmp_smoke arm=opt I=128 cps=2 ns=4 {B32} data=zero', f'name=bxmp_smoke arm=opt I=128 cps=2 ns=4 {RIDGE_BASE} data=urand',
          f'name=bxmp_smoke arm=opt I=128 {RIDGE_BASE} data=urand', f'name=bxmp_smoke arm=naive I=0 {RIDGE_BASE} data=zero']
    return rounds(it, 1, seed)

def bxmp(seed):
    return rounds(_mp_a() + _mp_b() + _mp_ab('bxmp_ab'), 2, seed)

def bxmp_ref(seed):
    return rounds(_mp_ab('bxmp_ref'), 2, seed)


# --- ridge curve with two producers (results/ridge_below_mp.md, follow-up): opt at I = 128-512 with np = 1 and np = 2,
# urand / zero pairs, n = 148, anchors naive I = 0 and inf. bxmp_ridge runs build/ridge/producer_threads; below_ridgeref runs the
# unchanged build/ridge/ridge (run.sh maps below_* to it) with the same keys on the same boards: the A/B gate (np = 1
# against ridge.cu, per board within 1 %) before the np = 2 rows are used.
# Predictions (reference only): A/B within 0.5 %. zero (no cap): np = 2 = np = 1 within 0.5 % at all I (HBM-bound at I <= 256,
# tensor-bound above; the producer floor is below both at 1849 MHz). urand (cap): np = 2 raises the rate by 5-8 % at
# I = 128 and 1-3 % at I = 192 (the clock falls to about 700-900 MHz); at I >= 256 within 1 % (k x 128 >= 512 cycles
# per tile is above the floor), the clock within 2 %.
RR_I = (128, 192, 256, 320, 384, 512)
def _rr(nm, nps):
    it = [PAIR(f'name={nm} arm=opt I={I} np={np} {RIDGE_BASE}') for I in RR_I for np in nps]
    return it + [PAIR(f'name={nm} arm=naive I={I} {RIDGE_BASE}') for I in (0, 'inf')]
def bxmp_ridge_smoke(seed):   # the new kernels (k = 4, 5, 6, 8; np = 1, 2), 1 round, urand only
    return rounds([f'name=bxmp_ridge_smoke arm=opt I={I} np={np} {RIDGE_BASE} data=urand' for I in (256, 320, 384, 512) for np in (1, 2)], 1, seed)
def bxmp_ridge(seed):
    return rounds(_rr('bxmp_ridge', (1, 2)), 2, seed)
def below_ridgeref(seed):   # build/ridge/ridge (no np key; the binary ignores it)
    return rounds([PAIR(f'name=below_ridgeref arm=opt I={I} {RIDGE_BASE}') for I in RR_I] +
                  [PAIR(f'name=below_ridgeref arm=naive I={I} {RIDGE_BASE}') for I in (0, 'inf')], 2, seed)


# A/B repeat (after job 25154: one board at opt I = 320 zero was +3.66 %, the sets ran one after the other). The zero rows
# at I = 256-384 run at the cap (clock 1685-1776 MHz). Here the two binaries alternate by set: a (mp np = 1), a (ridge),
# b (mp), b (ridge), 3 rounds each. Prediction (reference only): per-board difference within 1 % (the 3.66 % was drift).
def _rrz(nm, extra): return rounds([f'name={nm} arm=opt I={I} {extra}{RIDGE_BASE} data=zero' for I in (256, 320, 384)], 3, 0)
def bxmp_rrza(seed): return [l for l in _rrz('bxmp_rrz', 'np=1 ')]
def below_rrza(seed): return [l for l in _rrz('below_rrz', '')]
def bxmp_rrzb(seed): return [l for l in _rrz('bxmp_rrz', 'np=1 ')][::-1]


# --- one job for all the ridge numbers (blog section 7 and appendix A4). Before this, section 7 used ridge_arms (job 25045,
# I <= 512) and ridge_high (job 25049, I >= 640, inf), and A4 used bxmp_ridge (job 25154): the same key gave two values
# (I = 192 urand: 1016 and 1029 MHz). Here all keys run in one job on the same boards. No kernel change.
# ridge_one_a / ridge_one_b: build/ridge/ridge (run.sh maps ridge_* to it), name=ridge_one. opt at I = 128-2048, naive
#   I = 0 / inf anchors, urand / zero pairs, n = 148; plus the n = 96 zero rows (no cap): opt I = 128-384, naive I = 0 / inf.
# bxmp_one_a / bxmp_one_b: build/ridge/producer_threads, name=bxmp_one: opt np = 2 at I = 128-512 (urand / zero), naive I = 0 / inf zero.
#   np = 1 is the ridge_one rows (the A/B gates of jobs 25154 / 25155 passed: mp np = 1 = ridge.cu within 1 %).
# Order in the job: ridge_one_a, bxmp_one_a, bxmp_one_b, ridge_one_b (ABBA, one round per set, so 2 rounds per key).
# Predictions (reference only; they must not steer the analysis):
#   P1 ridge_one urand: rate within 2 % and clock within 25 MHz of jobs 25045 / 25049 at each I.
#   P2 ridge_one zero, n = 148: >= 99 % of min(I BW, P) at I = 256-384; 92-96 % at I = 128-192.
#   P3 n = 96 zero: within 1 % of the ridge_loop n = 96 rows: 100 % of the roofline at I = 256-384, about 94 % at 128-192.
#   P4 np = 2 against np = 1 (urand): rate +5-8 % at I = 128, +1-3 % at I = 192, within 1 % at I >= 256; clock lower at 128-192.
RO_I = (128, 192, 256, 320, 384, 512, 640, 768, 1024, 1536, 2048)
def _ro():
    it = [PAIR(f'name=ridge_one arm=opt I={I} {RIDGE_BASE}') for I in RO_I]
    it += [PAIR(f'name=ridge_one arm=naive I={I} {RIDGE_BASE}') for I in (0, 'inf')]
    n96 = RIDGE_BASE.replace('n=148', 'n=96')
    it += [f'name=ridge_one arm=opt I={I} {n96} data=zero' for I in (128, 192, 256, 320, 384)]
    return it + [f'name=ridge_one arm=naive I={I} {n96} data=zero' for I in (0, 'inf')]
def _bo():
    it = [PAIR(f'name=bxmp_one arm=opt I={I} np=2 {RIDGE_BASE}') for I in RR_I]
    return it + [f'name=bxmp_one arm=naive I={I} {RIDGE_BASE} data=zero' for I in (0, 'inf')]
# rep: replication (2026-11-24) of two single-job claims, on all good boards (8 ranks).
# The 2.5 s burst at n = 148 (second step, as wa/w4long), one burst at n = 112 (first step, as p1 n = 112, T = 100 / 500),
# and a 500 ms burst at n = 148 as the reference for the first step in the same job.
def rep(seed):
    it = [PAIR('name=w4long n=148 T=2500 pat=G50,H2500,G500 gap=sparse')]
    it += [PAIR(f'name=p1 T={T} n=112 pat=G50,H{T},G1000 gap=sparse') for T in (100, 500)]
    it.append(PAIR('name=p1 T=500 n=148 pat=G50,H500,G1000 gap=sparse'))
    return rounds(it, 8, seed)


# gv_smoke: GEMV light work (V = 8 GB bf16 W in HBM, W = 32 MB W in L2) as in s3: rested (B = 0), after a 100 ms urand burst, zero-data control.
# Light windows 0-20 / 20-50 / 50-100 ms (LX). Plus the plain pattern G50,H100,<x>150.
def gv_smoke(seed):
    it = []
    for x in ('V', 'W'):
        it.append(f'name=gvs X={x} B=0 n=148 pat=G50,{LX(x)},G200 gap=quiet data=urand')
        it.append(f'name=gvs X={x} B=100 n=148 pat=G50,H100,{LX(x)},G200 gap=quiet data=urand')
        it.append(f'name=gvs X={x} B=100 n=148 pat=G50,H100,{LX(x)},G200 gap=quiet data=zero')
        it.append(f'name=gvp X={x} n=148 pat=G50,H100,{x}150 gap=sparse data=urand')
        it.append(f'name=gvp X={x} n=148 pat=G50,H100,{x}150 gap=sparse data=zero')
    return rounds(it, 3, seed)


# gv2_smoke: gv_smoke for the ld GEMV (V, W) and the TMA-fed GEMV (Y = 8 GB W in HBM, Z = 32 MB W in L2) in one job,
# plus a rested 1000 ms row of each (the steady rate).
def gv2_smoke(seed):
    it = []
    for x in ('V', 'W', 'Y', 'Z'):
        it.append(f'name=gvs X={x} B=0 n=148 pat=G50,{LX(x)},G200 gap=quiet data=urand')
        it.append(f'name=gvs X={x} B=100 n=148 pat=G50,H100,{LX(x)},G200 gap=quiet data=urand')
        it.append(f'name=gvs X={x} B=100 n=148 pat=G50,H100,{LX(x)},G200 gap=quiet data=zero')
        it.append(f'name=gvl X={x} B=0 n=148 pat=G50,{x}1000,G200 gap=quiet data=urand')
    return rounds(it, 3, seed)


# gv10: the TMA-fed GEMVs Y (8 GB W in HBM) and Z (32 MB W in L2) for 200 ms in 20 windows of 10 ms (a throughput time series):
# rested (B = 0), after a 100 ms burst with urand and zero data; plus the burst with idle after it (name gvi), the clock reference.
L10 = lambda x: ',G0.001,'.join([f'{x}10'] * 20)
def gv10(seed):
    it = []
    for x in ('Y', 'Z'):
        it.append(f'name=gv10 X={x} B=0 n=148 pat=G50,{L10(x)},G200 gap=quiet data=urand')
        for d in ('urand', 'zero'): it.append(f'name=gv10 X={x} B=100 n=148 pat=G50,H100,{L10(x)},G200 gap=quiet data={d}')
    for d in ('urand', 'zero'): it.append(f'name=gvi X=- B=100 n=148 pat=G50,H100,G400 gap=quiet data={d}')
    return rounds(it, 4, seed)


# gv10v: gv10 for the first GEMV kernel V (8 GB W in HBM, plain loads, 1 row per warp, about 4.8 TB/s: not memory-bound),
# the "unoptimized HBM GEMV" comparison for the blog. Same rows as gv10, plus the idle reference gvi.
def gv10v(seed):
    it = [f'name=gv10 X=V B=0 n=148 pat=G50,{L10("V")},G200 gap=quiet data=urand']
    for d in ('urand', 'zero'): it.append(f'name=gv10 X=V B=100 n=148 pat=G50,H100,{L10("V")},G200 gap=quiet data={d}')
    for d in ('urand', 'zero'): it.append(f'name=gvi X=- B=100 n=148 pat=G50,H100,G400 gap=quiet data={d}')
    return rounds(it, 6, seed)


# gv10u: the old plain-load GEMV loop with per-CTA rows (phase U: CTA b owns 1/n of the 8 GB W, as Y does), so no read hits in L2
# from other CTAs. Rows: the gv10 rows for U, the idle reference gvi, and the rested rows of gv2_smoke (gvs B=0 100 ms, gvl 1000 ms).
def gv10u(seed):
    it = [f'name=gv10 X=U B=0 n=148 pat=G50,{L10("U")},G200 gap=quiet data=urand']
    for d in ('urand', 'zero'): it.append(f'name=gv10 X=U B=100 n=148 pat=G50,H100,{L10("U")},G200 gap=quiet data={d}')
    for d in ('urand', 'zero'): it.append(f'name=gvi X=- B=100 n=148 pat=G50,H100,G400 gap=quiet data={d}')
    it.append(f'name=gvs X=U B=0 n=148 pat=G50,{LX("U")},G200 gap=quiet data=urand')
    it.append('name=gvl X=U B=0 n=148 pat=G50,U1000,G200 gap=quiet data=urand')
    return rounds(it, 6, seed)

def ridge_one_a(seed): return rounds(_ro(), 1, seed)
def ridge_one_b(seed): return rounds(_ro(), 1, seed + 1000)
def bxmp_one_a(seed): return rounds(_bo(), 1, seed)
def bxmp_one_b(seed): return rounds(_bo(), 1, seed + 1000)
def below_rrzb(seed): return [l for l in _rrz('below_rrz', '')][::-1]


SETS = {'p1': (p1, 10), 'p2': (p2, 20), 'p3': (p3, 30), 'l1': (l1, 40), 'l3': (l3, 50),
        'rul': (rul, 70), 'wa': (wa, 80), 'wb': (wb, 90), 'e1s': (e1s, 100),
        'g0': (g0, 110), 'k': (k, 120), 't2': (t2, 140), 's3': (s3, 150), 'q4': (q4, 160), 'sm': (sm, 180), 'qs': (qs, 190),
        'qd': (qd, 210), 'qt': (qt, 220), 'qz': (qz, 230), 'qo': (qo, 280), 'qk': (qk, 290), 'qcs': (qcs, 300), 'qn': (qn, 310),
        'hm': (hm, 320), 'dom2': (dom2, 0),
        'domx': (domx, 0), 'cdx': (cdx, 260), 'cds': (cds, 270),
        'ridge_smoke': (ridge_smoke, 450), 'ridge_arms': (ridge_arms, 470), 'ridge_loop': (ridge_loop, 480),
        'ridge_high': (ridge_high, 490), 'below_smoke': (below_smoke, 500), 'below_n': (below_n, 510),
        'below_ab': (below_ab, 520), 'belowb_smoke': (belowb_smoke, 530), 'belowb': (belowb, 540), 'belowbd_smoke': (belowbd_smoke, 550),
        'bxring_smoke': (bxring_smoke, 600), 'bxring': (bxring, 610), 'bxring_ref': (bxring_ref, 620),
        'bxts_smoke': (bxts_smoke, 650), 'bxts': (bxts, 660), 'bxts_ref': (bxts_ref, 670),
        'bxbox_smoke': (bxbox_smoke, 700), 'bxbox': (bxbox, 710), 'bxbox_pf': (bxbox_pf, 720), 'bxbox_mc': (bxbox_mc, 730), 'bxbox_ref': (bxbox_ref, 740),
        'bxmp_smoke': (bxmp_smoke, 750), 'bxmp': (bxmp, 760), 'bxmp_ref': (bxmp_ref, 770),
        'bxmp_ridge_smoke': (bxmp_ridge_smoke, 775), 'bxmp_ridge': (bxmp_ridge, 780), 'below_ridgeref': (below_ridgeref, 790),
        'bxmp_rrza': (bxmp_rrza, 800), 'below_rrza': (below_rrza, 800), 'bxmp_rrzb': (bxmp_rrzb, 800), 'below_rrzb': (below_rrzb, 800),
        'ridge_one_a': (ridge_one_a, 810), 'ridge_one_b': (ridge_one_b, 810), 'bxmp_one_a': (bxmp_one_a, 820), 'bxmp_one_b': (bxmp_one_b, 820), 'rep': (rep, 830), 'gv_smoke': (gv_smoke, 840), 'gv2_smoke': (gv2_smoke, 850), 'gv10': (gv10, 860), 'gv10v': (gv10v, 870), 'gv10u': (gv10u, 880),
        'qgs': (qgs, 900), 'qgabA': (qgabA, 910), 'qgabB': (qgabB, 910),
        'qgo': (qgo, 920), 'qgy': (qgy, 930), 'qgk': (qgk, 940), 'qgt': (qgt, 950),
        'qrs': (qrs, 960), 'qrk': (qrk, 970), 'qrt': (qrt, 980)}

if __name__ == '__main__':
    os.makedirs(D, exist_ok=True)
    for name, (fn, s0) in SETS.items():
        for r in range(8 if name.startswith(('dom', 'cd', 'qo', 'qk', 'qcs', 'qn', 'rep', 'qg', 'qr')) else 4):
            open(f'{D}/{name}_r{r}.txt', 'w').write('\n'.join(fn(s0 + r)) + '\n')
        print(f'{name:11s} {sum(1 for _ in open(f"{D}/{name}_r0.txt")):4d} launches per GPU')
