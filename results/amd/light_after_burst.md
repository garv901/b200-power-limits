# Light work right after a 500 ms MFMA burst on MI300X (set amd_l3, job 582173)

Question: after A = 500 ms of MFMA on 304 CUs (random data), how fast does light work X run in the next g ms, compared with X after reset? And is a following 20 ms test burst slower?
X: copy (HBM, 2 x 8 GB), ffma (FMA chain on every CU), med152 (MFMA on 152 CUs, 19 per XCD), idle.
Script: `cd analysis && JOB_AMD_L3=582173 LM_DATA=../data python ../amd/analysis/amd_results.py l3`. B200 counterpart: `results/light_after_burst.md`, `results/heavy_after_burst.md`.
Hardware: one MI300X (gfx942, 304 CUs in 8 XCDs of 38, 750 W cap), host k002-004-v5 of the `mi3001x` partition, ROCm 7.2.0 (amdgpu driver 6.16.13). Kernel: `amd/kernel/burst.hip`, configs: `amd/harness/configs_amd.py`.
Clock = `clock64` (shader clock) / `wall_clock64` (100 MHz), median over all CUs that run. The smoke set checked that `clock64` counts the shader clock: ruler FMA per us / clock64 MHz = 0.1171 in every condition.
PPT = the `PPT_RESIDENCY_ACC` counter of `gpu_metrics` (v1.9) moved in that 1 ms sample. It is the analogue of the NVML 0x4 reason bit. Firmware power and clock in `gpu_metrics` are ~100 ms averages, so the time courses use `clock64` only.
**Single GPU.** These tables come from one job on one GPU (job 582173), so each cell is that GPU's median over events and [min, max] is the same value. Jobs 582174-582176 (two more GPUs) ran with the same configs; adding them to `JOB_AMD_*` turns the cells into median [min, max] over GPUs.

## Findings

1. **Light work loses little, and only in the first tens of ms.** ffma runs at 0.925 of its rested rate over g = 20 ms, 0.954 over 50 ms and 1.0 from 200 ms on.
   copy runs at 0.965 over 20 ms and >= 0.99 from 100 ms on. med152 runs at 0.99-1.01 for every g. B200 FFMA after a 500 ms burst is 0.836 over 0-20 ms.
2. **The gap clock is set by the light work, not by the burst.** With idle the clock is 2089 MHz from the first ms. With copy the clock falls from ~1600 to ~1230 MHz in the gap: HBM streaming alone lowers the clock (see `gemv_after_burst.md`).
3. **The 20 ms test burst after the gap is 5% faster than after reset when the gap ran ffma or med152** (1.05), and 1.0 after an idle gap.
   This is the opposite of a hangover. A likely cause is the start dip: after reset the first ms of a burst runs at ~1200 MHz, while after a busy gap the clock is already set near the burst level. Not checked further.


## Light work X for g ms right after A = 500 ms at 304 CUs (set amd_l3, 1 GPUs (k002-004-v5)); X rate / X rate after reset, and the clock in the gap

| X | g ms | X rate / after reset | gap clock, first 10 ms | gap clock, last 10 ms | 20 ms test burst / after reset | events |
|---|---|---|---|---|---|---|
| copy | 20 | 0.965 [0.965, 0.965] | 1588 [1588, 1588] | 1375 [1375, 1375] | 1.017 [1.017, 1.017] | 3 |
| copy | 50 | 0.986 [0.986, 0.986] | 1558 [1558, 1558] | 1262 [1262, 1262] | 1.011 [1.011, 1.011] | 3 |
| copy | 100 | 0.992 [0.992, 0.992] | 1562 [1562, 1562] | 1225 [1225, 1225] | 1.008 [1.008, 1.008] | 3 |
| copy | 200 | 0.995 [0.995, 0.995] | 1607 [1607, 1607] | 1235 [1235, 1235] | 1.010 [1.010, 1.010] | 3 |
| copy | 500 | 0.997 [0.997, 0.997] | 1611 [1611, 1611] | 1225 [1225, 1225] | 1.008 [1.008, 1.008] | 3 |
| ffma | 20 | 0.925 [0.925, 0.925] | 1595 [1595, 1595] | 1607 [1607, 1607] | 1.052 [1.052, 1.052] | 3 |
| ffma | 50 | 0.954 [0.954, 0.954] | 1600 [1600, 1600] | 1743 [1743, 1743] | 1.051 [1.051, 1.051] | 3 |
| ffma | 100 | 0.984 [0.984, 0.984] | 1597 [1597, 1597] | 1741 [1741, 1741] | 1.051 [1.051, 1.051] | 3 |
| ffma | 200 | 0.998 [0.998, 0.998] | 1597 [1597, 1597] | 1740 [1740, 1740] | 1.054 [1.054, 1.054] | 3 |
| ffma | 500 | 1.008 [1.008, 1.008] | 1596 [1596, 1596] | 1739 [1739, 1739] | 1.049 [1.049, 1.049] | 3 |
| med152 | 20 | 0.994 [0.994, 0.994] | 1691 [1691, 1691] | 1706 [1706, 1706] | 1.054 [1.054, 1.054] | 3 |
| med152 | 50 | 1.005 [1.005, 1.005] | 1699 [1699, 1699] | 1707 [1707, 1707] | 1.051 [1.051, 1.051] | 3 |
| med152 | 100 | 1.006 [1.006, 1.006] | 1694 [1694, 1694] | 1702 [1702, 1702] | 1.053 [1.053, 1.053] | 3 |
| med152 | 200 | 1.009 [1.009, 1.009] | 1692 [1692, 1692] | 1708 [1708, 1708] | 1.051 [1.051, 1.051] | 3 |
| med152 | 500 | 1.009 [1.009, 1.009] | 1694 [1694, 1694] | 1702 [1702, 1702] | 1.049 [1.049, 1.049] | 3 |
| idle | 20 | - | 2088 [2088, 2088] | 2089 [2089, 2089] | 1.007 [1.007, 1.007] | 3 |
| idle | 50 | - | 2089 [2089, 2089] | 2089 [2089, 2089] | 1.003 [1.003, 1.003] | 3 |
| idle | 100 | - | 2089 [2089, 2089] | 2089 [2089, 2089] | 1.004 [1.004, 1.004] | 3 |
| idle | 200 | - | 2089 [2089, 2089] | 2088 [2088, 2088] | 0.999 [0.999, 0.999] | 3 |
| idle | 500 | - | 2089 [2089, 2089] | 2088 [2088, 2088] | 1.001 [1.001, 1.001] | 3 |

copy = HBM copy over 2 x 8 GB (nontemporal loads and stores). med152 = the MFMA loop on 152 CUs (19 per XCD).
