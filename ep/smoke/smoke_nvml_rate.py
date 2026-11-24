"""Smoke (1 GPU): time of each NVML call used by the sampler, idle and under a DeepGEMM load.
Tells which call limits the sample rate."""
import os, sys, threading, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'harness'))
import numpy as np, pynvml as N, torch


def bench(h, n=300):
    calls = {
        'clock_sm': lambda: N.nvmlDeviceGetClockInfo(h, N.NVML_CLOCK_SM),
        'power_instant_field': lambda: N.nvmlDeviceGetFieldValues(h, [N.NVML_FI_DEV_POWER_INSTANT]),
        'power_usage': lambda: N.nvmlDeviceGetPowerUsage(h),
        'clock_reasons': lambda: N.nvmlDeviceGetCurrentClocksEventReasons(h),
        'energy': lambda: N.nvmlDeviceGetTotalEnergyConsumption(h),
        'violation': lambda: N.nvmlDeviceGetViolationStatus(h, N.NVML_PERF_POLICY_POWER),
    }
    out = {}
    for k, f in calls.items():
        t = []
        for _ in range(n):
            a = time.perf_counter(); f(); t.append(time.perf_counter() - a)
        out[k] = f'med {np.median(t)*1e3:.2f} ms p90 {np.percentile(t, 90)*1e3:.2f} ms'
    return out


def main():
    from nvml_sampler import _bus_id_of_cuda_device
    N.nvmlInit(); h = N.nvmlDeviceGetHandleByPciBusId(_bus_id_of_cuda_device(0).encode())
    print('idle', bench(h), flush=True)
    a = torch.randn(8192, 8192, device='cuda', dtype=torch.bfloat16)
    stop = threading.Event()
    def load():
        while not stop.is_set():
            for _ in range(20): a @ a
            torch.cuda.synchronize()
    th = threading.Thread(target=load); th.start(); time.sleep(1)
    print('busy', bench(h), flush=True)
    stop.set(); th.join()


if __name__ == '__main__':
    main()
