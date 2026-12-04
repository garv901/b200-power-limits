# GEMV after an MFMA burst on MI300X (set amd_gv, job 582173)

Question: how fast does a bf16 GEMV run in the 200 ms after a 100 ms MFMA burst at 304 CUs, compared with a GEMV after reset (B = 0)? Control: the same after a zero-data burst.
GEMV sizes: W = 2 MB (L2 of every XCD), X = 64 MB (Infinity Cache), V = 8 GB (HBM, one row order for all CUs), U = 8 GB (HBM, each CU owns its rows).
Script: `cd analysis && JOB_AMD_GV=582173 LM_DATA=../data python ../amd/analysis/amd_results.py gv`. B200 counterpart: `results/gemv_after_burst.md`.
Hardware: one MI300X (gfx942, 304 CUs in 8 XCDs of 38, 750 W cap), host k002-004-v5 of the `mi3001x` partition, ROCm 7.2.0 (amdgpu driver 6.16.13). Kernel: `amd/kernel/burst.hip`, configs: `amd/harness/configs_amd.py`.
Clock = `clock64` (shader clock) / `wall_clock64` (100 MHz), median over all CUs that run. The smoke set checked that `clock64` counts the shader clock: ruler FMA per us / clock64 MHz = 0.1171 in every condition.
PPT = the `PPT_RESIDENCY_ACC` counter of `gpu_metrics` (v1.9) moved in that 1 ms sample. It is the analogue of the NVML 0x4 reason bit. Firmware power and clock in `gpu_metrics` are ~100 ms averages, so the time courses use `clock64` only.
**Single GPU.** These tables come from one job on one GPU (job 582173), so each cell is that GPU's median over events and [min, max] is the same value. Jobs 582174-582176 (two more GPUs) ran with the same configs; adding them to `JOB_AMD_*` turns the cells into median [min, max] over GPUs.

## Findings

1. **After a random-data burst, only the first 10 ms of GEMV are slower**: X (Infinity Cache) 0.925, V 0.950, U 0.956 of the rate after reset; W (L2) is not slower (1.01).
   From 10 ms on every GEMV runs at 0.99-1.01. After a zero-data burst every window is 1.0-1.03. B200 L2 GEMV needs ~130 ms to recover.
2. **HBM GEMV runs at a low clock on its own.** V and U run at 1040-1230 MHz even after reset, at 3.9-4.3 TB/s (peak 5.3 TB/s). The clock does not limit them: the rate is the same after a burst.
3. **The Infinity Cache GEMV warms up over ~50 ms**: 5.6 -> 9.6 TB/s from 0-20 ms to 100-200 ms, while the clock falls from ~1730 to ~1500 MHz. The same happens after reset, so it is cache warm-up, not the cap.
4. **The L2 GEMV runs at 11.7-11.9 TB/s at ~1720 MHz**, slightly faster after a burst than after reset (1.01).
5. With an idle gap (gvi) the clock is 2087 MHz from the first 10 ms after the burst.


## GEMV for 200 ms after a 100 ms burst at 304 CUs (set amd_gv, 1 GPUs (k002-004-v5))

W = 2 MB W (L2-resident in every XCD), X = 64 MB W (Infinity Cache), V = 8 GB W (HBM, one global row order), U = 8 GB W, CU-owned rows.

| GEMV | after | TB/s 0-10 ms | TB/s 10-20 ms | TB/s 20-50 ms | TB/s 50-100 ms | TB/s 100-200 ms | MHz 0-10 ms | MHz 10-20 ms | MHz 20-50 ms | MHz 50-100 ms | MHz 100-200 ms | events |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| W | reset | 11.36 [11.36, 11.36] | 11.66 [11.66, 11.66] | 11.76 [11.76, 11.76] | 11.76 [11.76, 11.76] | 11.74 [11.74, 11.74] | 1657 [1657, 1657] | 1701 [1701, 1701] | 1716 [1716, 1716] | 1716 [1716, 1716] | 1712 [1712, 1712] | 4 |
| W | urand burst | 11.50 [11.50, 11.50] | 11.85 [11.85, 11.85] | 11.88 [11.88, 11.88] | 11.86 [11.86, 11.86] | 11.85 [11.85, 11.85] | 1717 [1717, 1717] | 1728 [1728, 1728] | 1732 [1732, 1732] | 1729 [1729, 1729] | 1729 [1729, 1729] | 4 |
| W | zero burst | 11.70 [11.70, 11.70] | 11.75 [11.75, 11.75] | 11.73 [11.73, 11.73] | 11.72 [11.72, 11.72] | 11.71 [11.71, 11.71] | 1696 [1696, 1696] | 1715 [1715, 1715] | 1712 [1712, 1712] | 1710 [1710, 1710] | 1708 [1708, 1708] | 4 |
| X | reset | 5.64 [5.64, 5.64] | 5.65 [5.65, 5.65] | 7.50 [7.50, 7.50] | 9.48 [9.48, 9.48] | 9.59 [9.59, 9.59] | 1681 [1681, 1681] | 1721 [1721, 1721] | 1616 [1616, 1616] | 1492 [1492, 1492] | 1500 [1500, 1500] | 4 |
| X | urand burst | 5.21 [5.21, 5.21] | 5.67 [5.67, 5.67] | 7.39 [7.39, 7.39] | 9.49 [9.49, 9.49] | 9.58 [9.58, 9.58] | 1732 [1732, 1732] | 1741 [1741, 1741] | 1617 [1617, 1617] | 1490 [1490, 1490] | 1500 [1500, 1500] | 4 |
| X | zero burst | 5.66 [5.66, 5.66] | 5.68 [5.68, 5.68] | 7.42 [7.42, 7.42] | 9.46 [9.46, 9.46] | 9.59 [9.59, 9.59] | 1754 [1754, 1754] | 1754 [1754, 1754] | 1608 [1608, 1608] | 1492 [1492, 1492] | 1501 [1501, 1501] | 4 |
| V | reset | 4.08 [4.08, 4.08] | 3.88 [3.88, 3.88] | 3.96 [3.96, 3.96] | 4.23 [4.23, 4.23] | 4.30 [4.30, 4.30] | 1108 [1108, 1108] | 1120 [1120, 1120] | 1175 [1175, 1175] | 1115 [1115, 1115] | 1099 [1099, 1099] | 4 |
| V | urand burst | 3.87 [3.87, 3.87] | 3.88 [3.88, 3.88] | 3.95 [3.95, 3.95] | 4.20 [4.20, 4.20] | 4.35 [4.35, 4.35] | 1472 [1472, 1472] | 1183 [1183, 1183] | 1190 [1190, 1190] | 1115 [1115, 1115] | 1043 [1043, 1043] | 4 |
| V | zero burst | 4.12 [4.12, 4.12] | 3.88 [3.88, 3.88] | 3.96 [3.96, 3.96] | 4.22 [4.22, 4.22] | 4.31 [4.31, 4.31] | 1168 [1168, 1168] | 1224 [1224, 1224] | 1193 [1193, 1193] | 1105 [1105, 1105] | 1042 [1042, 1042] | 4 |
| U | reset | 4.04 [4.04, 4.04] | 3.86 [3.86, 3.86] | 3.86 [3.86, 3.86] | 3.85 [3.85, 3.85] | 3.85 [3.85, 3.85] | 1083 [1083, 1083] | 1095 [1095, 1095] | 1165 [1165, 1165] | 1154 [1154, 1154] | 1154 [1154, 1154] | 4 |
| U | urand burst | 3.86 [3.86, 3.86] | 3.86 [3.86, 3.86] | 3.86 [3.86, 3.86] | 3.86 [3.86, 3.86] | 3.85 [3.85, 3.85] | 1394 [1394, 1394] | 1133 [1133, 1133] | 1161 [1161, 1161] | 1141 [1141, 1141] | 1130 [1130, 1130] | 4 |
| U | zero burst | 4.10 [4.10, 4.10] | 3.87 [3.87, 3.87] | 3.86 [3.86, 3.86] | 3.86 [3.86, 3.86] | 3.85 [3.85, 3.85] | 1158 [1158, 1158] | 1187 [1187, 1187] | 1158 [1158, 1158] | 1128 [1128, 1128] | 1135 [1135, 1135] | 4 |

## GEMV rate after the burst / the same window after reset

| GEMV | burst data | 0-10 ms | 10-20 ms | 20-50 ms | 50-100 ms | 100-200 ms |
|---|---|---|---|---|---|---|
| W | urand | 1.012 [1.012, 1.012] | 1.017 [1.017, 1.017] | 1.010 [1.010, 1.010] | 1.008 [1.008, 1.008] | 1.009 [1.009, 1.009] |
| W | zero | 1.030 [1.030, 1.030] | 1.008 [1.008, 1.008] | 0.997 [0.997, 0.997] | 0.996 [0.996, 0.996] | 0.997 [0.997, 0.997] |
| X | urand | 0.925 [0.925, 0.925] | 1.003 [1.003, 1.003] | 0.986 [0.986, 0.986] | 1.000 [1.000, 1.000] | 0.999 [0.999, 0.999] |
| X | zero | 1.005 [1.005, 1.005] | 1.004 [1.004, 1.004] | 0.990 [0.990, 0.990] | 0.998 [0.998, 0.998] | 1.001 [1.001, 1.001] |
| V | urand | 0.950 [0.950, 0.950] | 1.000 [1.000, 1.000] | 0.998 [0.998, 0.998] | 0.994 [0.994, 0.994] | 1.012 [1.012, 1.012] |
| V | zero | 1.011 [1.011, 1.011] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.999 [0.999, 0.999] | 1.003 [1.003, 1.003] |
| U | urand | 0.956 [0.956, 0.956] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| U | zero | 1.015 [1.015, 1.015] | 1.002 [1.002, 1.002] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |

## Reference: clock in the idle gap after the 100 ms burst (gvi)

| burst data | 0-10 ms | 10-20 | 20-50 | 50-100 | 100-200 | 200-400 | events |
|---|---|---|---|---|---|---|---|
| urand | 2087 [2087, 2087] | 2087 [2087, 2087] | 2087 [2087, 2087] | 2087 [2087, 2087] | 2087 [2087, 2087] | 2087 [2087, 2087] | 4 |
| zero | 2087 [2087, 2087] | 2087 [2087, 2087] | 2087 [2087, 2087] | 2087 [2087, 2087] | 2087 [2087, 2087] | 2087 [2087, 2087] | 4 |
