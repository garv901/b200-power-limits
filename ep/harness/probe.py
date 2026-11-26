"""In-kernel SM clock probe (libprobe.so, built from probe.cu): one 32-thread CTA on a side stream samples
(globaltimer ns, clock64) every >= 10 us; mark kernels on the work stream record globaltimer at stage edges.
NVML hides the fast power limiter (study/refcheck, study/l2clock), so the true clock during a stage comes from here.

    pr = Probe(max_marks)
    pr.start()                 # before the timed work
    pr.mark(i)                 # on the current stream, at each stage edge
    trace, marks, sm = pr.stop(n_marks)
While the probe runs, never call torch.cuda.synchronize() (device sync): it waits for the probe kernel.
    mhz = Probe.window_mhz(trace, t0, t1)
"""
import ctypes, os
import numpy as np
import torch

_LIB = None


def _lib():
    global _LIB
    if _LIB is None:
        _LIB = ctypes.CDLL(os.path.join(os.path.dirname(__file__), 'libprobe.so'))
        _LIB.pr_init.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
        _LIB.pr_start.argtypes = [ctypes.c_void_p]
        _LIB.pr_stop.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
        _LIB.pr_mark.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        _LIB.pr_marks.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        _LIB.pr_new_stream.restype = ctypes.c_void_p
    return _LIB


class Probe:
    def __init__(self, max_marks, cap=4_000_000):
        self.cap, self.max_marks = cap, max_marks
        rc = _lib().pr_init(cap, 1, max_marks)
        assert rc == 0, f'pr_init {rc}'
        self.side = _lib().pr_new_stream()            # non-blocking (see probe.cu)
        assert self.side
        self.buf = np.empty(2 * cap, dtype=np.uint64)
        # Load mark_k and probe_k now: with lazy module loading the first launch of a kernel waits for running
        # kernels, so a first mark during the spinning probe would wait until the probe ends.
        self.mark(0)
        self.start()
        self.stop(0)

    def start(self):
        rc = _lib().pr_start(ctypes.c_void_p(self.side))
        assert rc == 0, f'pr_start {rc}'

    def mark(self, i):
        if i < self.max_marks:
            _lib().pr_mark(ctypes.c_void_p(torch.cuda.current_stream().cuda_stream), 0, i)

    def stop(self, n_marks):
        # Stream sync only: a device sync would wait for the spinning probe kernel itself (it stops only on the flag).
        torch.cuda.current_stream().synchronize()
        sm = ctypes.c_int(-1)
        n = _lib().pr_stop(self.buf.ctypes.data_as(ctypes.c_void_p), ctypes.byref(sm))
        trace = self.buf[:2 * n].reshape(n, 2).copy()
        n_marks = min(n_marks, self.max_marks)
        marks = np.empty(n_marks, dtype=np.uint64)
        _lib().pr_marks(0, n_marks, marks.ctypes.data_as(ctypes.c_void_p))
        return trace, marks, sm.value

    @staticmethod
    def window_mhz(trace, t0, t1):
        """Mean SM clock (MHz) between globaltimer t0 and t1 (ns), from the first and last sample inside."""
        t = trace[:, 0]
        i0, i1 = np.searchsorted(t, t0), np.searchsorted(t, t1) - 1
        if i1 - i0 < 2:
            return float('nan')
        return float((trace[i1, 1] - trace[i0, 1]) / (trace[i1, 0] - trace[i0, 0]) * 1e3)
