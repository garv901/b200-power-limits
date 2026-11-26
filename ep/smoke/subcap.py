"""1 GPU: is zero data a fair "uncapped" reference for the expert GEMMs?
For each weight format and SM count (deep_gemm.set_num_sms), run the v4pro EP4 expert GEMMs (gate_up + down,
96 experts x 1024 rows) back to back for 1.5 s with urand and with zero data, with the in-kernel clock probe.
cycles/GEMM = time x true SM clock. If urand and zero need the same cycles, the urand/zero time ratio is all clock
(power limit); a cycles ratio above 1 is a data effect that zero data would wrongly count as cap loss.
At low SM counts urand should stay below the power limit (check MHz equal), giving a direct below-cap comparison.
"""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'harness'))
import numpy as np, torch, deep_gemm, pynvml
from shapes import SHAPES
from experts import ExpertBank, mk_alignment, contiguous_layout, gate_up, down, cast_act
from act_quant import swiglu_quant
from probe import Probe

sh = SHAPES['v4pro']
align = mk_alignment()
nl, tpe = 96, 1024
lay, m = contiguous_layout([tpe] * nl, align)
pr = Probe(16)
pynvml.nvmlInit()
hdl = pynvml.nvmlDeviceGetHandleByIndex(0)
full = deep_gemm.get_num_sms()
print('device SMs', full, flush=True)
for wfmt in ('fp4', 'fp8'):
    banks = {d: ExpertBank(sh, nl, data=d, seed=3, wfmt=wfmt) for d in ('urand', 'zero')}
    ins = {}
    for d in ('urand', 'zero'):
        xin = torch.randn(m, sh.hidden, dtype=torch.bfloat16, device='cuda') if d == 'urand' else torch.zeros(m, sh.hidden, dtype=torch.bfloat16, device='cuda')
        xq = cast_act(xin)
        ins[d] = (xq, swiglu_quant(gate_up(xq, banks[d], lay)))
    for n in (full, 96, 48, 24):
        deep_gemm.set_num_sms(n)
        res = {}
        for d in ('urand', 'zero', 'urand', 'zero'):   # abab
            xq, hq = ins[d]
            gate_up(xq, banks[d], lay); down(hq, banks[d], lay)   # warm the shape
            torch.cuda.synchronize(); time.sleep(1.5)
            v0 = pynvml.nvmlDeviceGetViolationStatus(hdl, pynvml.NVML_PERF_POLICY_POWER).violationTime
            pr.start()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            pr.mark(0); e0.record()
            k = 0; t_end = time.time() + 1.5
            while time.time() < t_end:
                for _ in range(4):
                    gate_up(xq, banks[d], lay); down(hq, banks[d], lay)
                k += 4
                torch.cuda.current_stream().synchronize()   # no device sync while the probe spins
            e1.record(); pr.mark(1)
            tr, mk, _ = pr.stop(2)
            v1 = pynvml.nvmlDeviceGetViolationStatus(hdl, pynvml.NVML_PERF_POLICY_POWER).violationTime
            ms = e0.elapsed_time(e1) / k
            # clock over the whole window and over its first 30 ms
            mhz = Probe.window_mhz(tr, mk[0], mk[1])
            mhz0 = Probe.window_mhz(tr, mk[0], mk[0] + 30_000_000)
            res.setdefault(d, []).append((ms, mhz, mhz0, (v1 - v0) / 1e6, len(tr)))
        u, z = np.array(res['urand']), np.array(res['zero'])
        um, zm = u.mean(0), z.mean(0)
        print(f'{wfmt} sms {n:3d}: ms/layer urand {um[0]:.3f} zero {zm[0]:.3f} ratio {um[0] / zm[0]:.3f} | '
              f'MHz urand {um[1]:.0f} (first 30 ms {um[2]:.0f}) zero {zm[1]:.0f} | cycles ratio urand/zero {um[0] * um[1] / (zm[0] * zm[1]):.3f} | '
              f'power-limit ms urand {um[3]:.0f} zero {zm[3]:.0f} | probe samples {int(um[4])} | reps ms {u[:, 0].round(3).tolist()} {z[:, 0].round(3).tolist()}',
              flush=True)
    del banks, ins
    deep_gemm.set_num_sms(full)
print('ok')
