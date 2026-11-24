"""Smoke 1 (1 GPU): DeepGEMM FP8 grouped GEMM on each model's EP4 prefill shape.

Checks: (a) result matches a BF16 reference for expert 0; (b) speed; (c) 2 s of back-to-back expert
layers with random and zero data: SM clock, power, clocks-event reasons, power-violation time.
usage: python smoke_deepgemm.py <out.json>
"""
import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'harness'))
import numpy as np
import torch
from shapes import SHAPES
from experts import ExpertBank, contiguous_layout, mk_alignment, cast_act, gate_up, down, swiglu, expert_layer, calc_diff, make_tensor
from nvml_sampler import Sampler

EP, TOKENS_PER_RANK = 4, 16384


def main():
    out = {'ep': EP, 'tokens_per_rank': TOKENS_PER_RANK, 'models': {}}
    align_m = mk_alignment()
    out['mk_alignment'] = align_m
    print(f'GPU {torch.cuda.get_device_name()} alignment {align_m}', flush=True)


    def time_fn(fn, iters=20, warm=5):
        for _ in range(warm):
            fn()
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(iters):
            fn()
        e.record()
        torch.cuda.synchronize()
        return s.elapsed_time(e) / iters / 1e3


    for name, sh in SHAPES.items():
        nl = sh.local_experts(EP)
        t_mean = int(round(sh.mean_tokens_per_expert(TOKENS_PER_RANK, EP)))
        tpe = [t_mean] * nl
        layout, m = contiguous_layout(tpe, align_m)
        r = {'local_experts': nl, 'tokens_per_expert': t_mean, 'rows': m}
        for data in ('urand', 'zero'):
            bank = ExpertBank(sh, nl, data=data, keep_bf16_expert0=(data == 'urand'))
            x = make_tensor((m, sh.hidden), data)
            x[layout < 0] = 0
            xq = cast_act(x)
            if data == 'urand':
                h = gate_up(xq, bank, layout)
                ref = x[:t_mean].float() @ bank.ref[0].float().t()
                r['diff_gate_up_expert0'] = calc_diff(h[:t_mean], ref)
                hq = cast_act(swiglu(h))
                y = down(hq, bank, layout)
                ref2 = swiglu(h[:t_mean]).float() @ bank.ref[1].float().t()
                r['diff_down_expert0'] = calc_diff(y[:t_mean], ref2)
                flop_gu = 2 * sum(tpe) * sh.gate_up_nk()[0] * sh.hidden
                flop_dn = 2 * sum(tpe) * sh.hidden * sh.inter
                t_gu = time_fn(lambda: gate_up(xq, bank, layout))
                t_dn = time_fn(lambda: down(hq, bank, layout))
                t_layer = time_fn(lambda: expert_layer(xq, bank, layout))
                r.update(t_gate_up_ms=t_gu * 1e3, tflops_gate_up=flop_gu / t_gu / 1e12,
                         t_down_ms=t_dn * 1e3, tflops_down=flop_dn / t_dn / 1e12, t_layer_ms=t_layer * 1e3,
                         t_pass_ms=t_layer * 1e3 * sh.layers)
            # 2 s of back-to-back expert layers
            torch.cuda.synchronize()
            time.sleep(1.0)
            with Sampler(0) as s:
                t0 = time.time(); n = 0
                while time.time() - t0 < 2.0:
                    for _ in range(10):
                        expert_layer(xq, bank, layout)
                    torch.cuda.synchronize(); n += 10
                dt = time.time() - t0
            smp = s.result['samples']
            busy = smp[(smp[:, 0] > t0 + 0.2) & (smp[:, 0] < t0 + dt)]
            r[f'sustained_{data}'] = {
                'layers_per_s': n / dt, 'n_samples': int(len(smp)),
                'sample_period_ms': float(np.median(np.diff(smp[:, 0])) * 1e3) if len(smp) > 2 else None,
                'sm_mhz_median': float(np.median(busy[:, 1])), 'sm_mhz_p5': float(np.percentile(busy[:, 1], 5)),
                'power_w_median': float(np.median(busy[:, 2]) / 1e3),
                'mean_power_w_energy': float((smp[-1, 4] - smp[0, 4]) / (smp[-1, 0] - smp[0, 0]) / 1e3),
                'reasons': sorted({hex(int(v)) for v in busy[:, 3]}),
                'power_violation_ms': (s.result['viol_ns'][1] - s.result['viol_ns'][0]) / 1e6,
                'limit_w': s.result['limit_mW'] / 1e3}
            del bank, x, xq
            torch.cuda.empty_cache()
        out['models'][name] = r
        print(name, json.dumps(r), flush=True)

    json.dump(out, open(sys.argv[1], 'w'), indent=1)


if __name__ == '__main__':
    main()
