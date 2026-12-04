"""Smoke check of build/amd/burst (set amd_smoke): placement, reset, MFMA speed and clock, probe overhead, every light kind,
and the clock64 / ruler agreement. Run: cd analysis && LM_DATA=../data JOB_AMD_SMOKE=<job> python ../amd/analysis/smoke_amd.py"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'analysis'))
import lmdata  # noqa: E402
from lmdata import load, wmed, heavy, table, h2  # noqa: E402

lmdata.JOBS.setdefault('amd_smoke', os.environ.get('JOB_AMD_SMOKE', ''))
UNIT = {'C': ('TB/s', 1e-12), 'F': ('TFLOP/s', 1e-12), 'S': ('TB/s', 1e-12), 'L': ('TB/s', 1e-12), 'N': ('TB/s', 1e-12),
        'P': ('Ghop/s', 1e-9), 'V': ('TB/s', 1e-12), 'W': ('TB/s', 1e-12), 'X': ('TB/s', 1e-12), 'U': ('TB/s', 1e-12)}


def main():
    R = load('amd_smoke')
    print(f'rows {len(R)}; placement errors {sum(r["placement_errors"] for r in R)}; reset_ok all: {all(r["reset_ok"] for r in R)}; '
          f'gpu {sorted({r["gpu"] for r in R})}')
    h2('MFMA bursts: TFLOP/s, clock64 MHz and ruler FMA/us (all-CU median, 10-90 % of the burst)')
    body = []
    for r in R:
        for i in heavy(r) + [j for j, k in enumerate(r['ph_kind']) if k == 4]:
            a, b = r['ph_start_ms'][i], r['ph_end_ms'][i]; lo, hi = a + 0.1 * (b - a), a + 0.9 * (b - a)
            tf = r['ph_batches'][i] * r['fl_b'] / ((b - a) * 1e-3) * 1e-12
            body.append([r['name'], r['cfg'].get('n'), r['cfg'].get('xcds', '-'), r['cfg'].get('hr', 'all'), r['data'], f'{tf:.0f}',
                         f'{wmed(r, lo, hi):.0f}', f'{wmed(r, lo, hi, q=1):.1f}', f'{r["w_max"]:.0f}', f'{r["share4"]:.2f}',
                         ' '.join(f'{wmed(r, lo, hi, d=d):.0f}' for d in range(8))])
    table(['name', 'n', 'xcds', 'hr', 'data', 'TFLOP/s', 'clk64 MHz', 'ruler FMA/us', 'W max', 'PPT share', 'clk64 per XCD'], body)
    h2('Light kinds alone after reset (100 ms)')
    body = []
    for r in R:
        if r['name'] != 'sm_x': continue
        x = r['cfg']['X']; i = 1; a, b = r['ph_start_ms'][i], r['ph_end_ms'][i]; u, s = UNIT[x]
        body.append([x, f'{r["ph_light"][i] / ((b - a) * 1e-3) * s:.2f} {u}', f'{wmed(r, a + 10, b - 10):.0f}', f'{r["w_max"]:.0f}'])
    table(['kind', 'rate', 'clk64 MHz', 'W max'], body)
    h2('Clock probe: ruler FMA/us divided by clock64 MHz in idle gaps and in bursts (constant if clock64 counts the shader clock)')
    rat = [(r['name'], wmed(r, a, b, q=1) / wmed(r, a, b)) for r in R for (a, b) in [(5, 45)] if wmed(r, a, b) > 0 and wmed(r, a, b, q=1) > 0]
    print('gap 5-45 ms ratio:', np.round([x for _, x in rat], 4))


if __name__ == '__main__':
    main()
