"""Per-GPU NVML sampler in a separate process (no GIL contention with the harness).

Samples at ~1 ms: host time, SM clock (MHz), instant power (mW), clocks-event reasons, energy (mJ).
The energy counter call takes 3-7 ms (job 25316), so it is read every ENERGY_EVERY_S only; other rows repeat the last value.
Also reads the power-cap violation counter (ns) at start and stop.
The GPU is selected by PCI bus id, so the CUDA_VISIBLE_DEVICES order does not matter.
"""
import multiprocessing as mp
import time

import numpy as np


def _bus_id_of_cuda_device(dev):
    import torch
    p = torch.cuda.get_device_properties(dev)
    return f'{p.pci_domain_id:08x}:{p.pci_bus_id:02x}:{p.pci_device_id:02x}.0'


def _handle(N, bus):
    return N.nvmlDeviceGetHandleByPciBusId(bus.encode() if isinstance(bus, str) else bus)


def _violation_ns(N, h):
    try:
        v = N.nvmlDeviceGetViolationStatus(h, N.NVML_PERF_POLICY_POWER)
        return int(v.violationTime)
    except Exception:
        return -1


ENERGY_EVERY_S = 0.1


def _die_with_parent():
    """SIGKILL this process when the parent dies (a rank that aborts in C++ skips the daemon cleanup; job 25338)."""
    import ctypes, os, signal
    ctypes.CDLL('libc.so.6', use_errno=True).prctl(1, signal.SIGKILL)   # PR_SET_PDEATHSIG
    if os.getppid() == 1:
        os._exit(0)


def _run(bus, period_s, stop, out_q, max_samples, ready=None):
    _die_with_parent()
    import pynvml as N
    N.nvmlInit()
    h = _handle(N, bus)
    fi = [N.NVML_FI_DEV_POWER_INSTANT] if hasattr(N, 'NVML_FI_DEV_POWER_INSTANT') else []
    buf = np.zeros((max_samples, 5), dtype=np.float64)
    v0 = _violation_ns(N, h)
    n = 0
    next_t = time.perf_counter()
    e, t_e = N.nvmlDeviceGetTotalEnergyConsumption(h), time.time()
    while not stop.is_set() and n < max_samples:
        t = time.time()
        clk = N.nvmlDeviceGetClockInfo(h, N.NVML_CLOCK_SM)
        if fi:
            fv = N.nvmlDeviceGetFieldValues(h, fi)[0]
            pw = fv.value.uiVal if fv.nvmlReturn == 0 else -1
        else:
            pw = N.nvmlDeviceGetPowerUsage(h)
        try:
            rs = N.nvmlDeviceGetCurrentClocksEventReasons(h)
        except Exception:
            rs = -1
        if t - t_e >= ENERGY_EVERY_S:
            e, t_e = N.nvmlDeviceGetTotalEnergyConsumption(h), t
        buf[n] = (t, clk, pw, rs, e)
        n += 1
        if n == 1 and ready is not None:
            ready.set()
        next_t += period_s
        d = next_t - time.perf_counter()
        if d > 0:
            time.sleep(d)
        else:
            next_t = time.perf_counter()
    v1 = _violation_ns(N, h)
    out_q.put({'bus': bus, 'samples': buf[:n], 'viol_ns': (v0, v1),
               'limit_mW': N.nvmlDeviceGetEnforcedPowerLimit(h)})


class Sampler:
    """with Sampler(dev) as s: ...; then s.result = {'samples': [t, clk, mW, reasons, mJ], 'viol_ns': ...}"""

    COLS = ('t_host', 'sm_mhz', 'power_mw', 'reasons', 'energy_mj')

    def __init__(self, dev=0, period_s=0.001, max_s=600):
        self.bus = _bus_id_of_cuda_device(dev)
        self.period_s = period_s
        self.max_samples = int(max_s / period_s) + 10
        self.result = None

    def __enter__(self):
        ctx = mp.get_context('spawn')
        self.stop, self.q, self.ready = ctx.Event(), ctx.Queue(), ctx.Event()
        self.p = ctx.Process(target=_run, args=(self.bus, self.period_s, self.stop, self.q, self.max_samples, self.ready), daemon=True)
        self.p.start()
        # spawn re-imports the parent's main module (torch etc.), which can take seconds: wait for the first sample
        # (2026-11-26: with a fixed 0.2 s sleep, short runs on the 8-GPU VM got no samples at all)
        self.ready.wait(timeout=120)
        time.sleep(0.2)
        return self

    def __exit__(self, *exc):
        time.sleep(0.05)
        self.stop.set()
        self.result = self.q.get(timeout=60)
        self.p.join(timeout=10)
        return False
