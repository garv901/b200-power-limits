"""E4 co-location configs for toggle/e4/schedule_w (same arms as set qgk in harness/configs.py).
python3 coloc_cfg.py <seed> > cfg.txt
Arms: Ap-Y / Ap-Z (MMA pool, then the GEMV pool, on all 148 SMs) and S64-Y / S96-Z (MMA on n SMs, the GEMV on the rest,
shared pools). MMA tiles urand and zero (PAIR). 4 rounds, shuffled. The GEMV weights are set per process by env WFILL."""
import random, sys
HQ, Y100, Z100 = 135600, 4800.0, 7440.0
POOL = {'Y': f'pool={HQ * 148}:0:0:0:{3 * Y100 * 148}:0', 'Z': f'pool={HQ * 148}:0:0:0:0:{3 * Z100 * 148}'}
it = []
for x, n in (('Y', 64), ('Z', 96)):
    it.append(f'name=e4c arm=Ap-{x} X={x} hr=none {POOL[x]} pat=Hp,{x}p')
    it.append(f'name=e4c arm=S{n}-{x} X={x} hr=none {POOL[x]} nh={n} pat=Hp,{x}p patb={x}p,Hp')
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
for r in range(4):
    seq = [f'{b} data={d}' for b in it for d in ('urand', 'zero')]; random.Random(seed * 100 + r).shuffle(seq)
    for l in seq: print(f'{l} round={r}')
