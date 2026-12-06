# Order after a burst and time chunking on MI300X (set amd_qc, job 589175)

Question: do the two schedule levers that work through the time after a burst (order, chunking) change the time of fixed work on MI300X?
Arms (quota mode: every CU does its own share of each phase):
- O4-HCF / O4-HFC: four ~100 ms MFMA bursts on 304 CUs, each followed by ~100 ms of copy (C) and ~100 ms of FMA (F) in either order (HCF: copy in the time right after the burst).
- O4-HYZ / O4-HZY: the same with the HBM GEMV (Y) and the L2 GEMV (Z).
- A-X / B10-X (X = F, Z): ~600 ms of MFMA then ~300 ms of X (A), or the same work in 60 chunks of (MFMA, X) (B10).
  Quota-mode F and Z run slower than the pool rates that set the quotas (`schedule_corunner.md`, calibration), so these phases are longer than the nominal ms.

Gain = time of the second arm / time of the first arm - 1 (positive = the first arm is faster). Cap-attributable part = (1 + urand gain) / (1 + zero gain) - 1.
Script: `cd analysis && LM_DATA=../data JOB_AMD_QC=589175 python ../amd/analysis/schedule_amd.py qc`.
B200 counterpart: `results/schedule_light_corunner.md` (qo), `results/schedule_gemv.md` (qgo, qgt), `results/schedule_shared_pools.md` (qt).
Hardware: one MI300X (gfx942, 304 CUs in 8 XCDs of 38, 750 W cap), host k002-004-v4 of the `mi3001x` partition, ROCm 7.2.0 (amdgpu driver 6.16.13).
Kernel: `amd/kernel/schedule.hip`, configs: `amd/harness/configs_amd.py`. hr=none, 5 rounds, urand/zero pairs. 80 rows, all with reset_ok and no placement errors.
**Single GPU.** Each cell is median [min, max] over the 5 rounds of one GPU. Jobs with ranks 1-3 are queued. Zero data is not a clean no-cap control at 304 CUs (see `schedule_corunner.md`).

## Findings

1. **Order does not matter.** O4-HCF is 0.7 % slower than O4-HFC (urand), -0.4 % with zero; cap-attributable part -0.2 %.
   O4-HYZ against O4-HZY: -0.3 % (urand), -0.2 % (zero), cap-attributable part 0.0 %.
   On B200 the same arms gave a cap part of +0.95 % (HCF) and +1.49 % (HYZ), because the clock stays low for ~100 ms after a burst. MI300X has no such slow time (`light_after_burst.md`, `gemv_after_burst.md`), so there is nothing for the order to use.
2. **Time chunking does not matter.** B10-F against A-F: +0.2 % (urand), -0.1 % (zero), cap part +0.3 %. B10-Z against A-Z: -0.2 % (urand), -0.6 % (zero), cap part +0.5 %.
   On B200, B10-Z gave a cap part of +4.9 %. On MI300X the clock follows the load within 1 ms, so a 10 ms MFMA chunk runs at the same clock as a long burst.
3. **Phase boundaries are cheap.** 60 chunks (120 phase boundaries) cost at most 0.2 % (B10-Z, urand), about 2 ms in total.


| arm | vs | urand ms | zero ms | urand gain | zero gain | cap-attributable | urand J | zero J |
|---|---|---|---|---|---|---|---|---|
| O4-HCF | O4-HFC | 1248.2 [1247.3, 1249.1] | 1148.8 [1146.9, 1150.8] | -0.7 [-0.9, -0.7] % | -0.4 [-0.9, -0.2] % | -0.2 [-0.5, +0.1] % | 932 | 858 |
| O4-HYZ | O4-HZY | 1514.0 [1512.3, 1516.8] | 1404.7 [1402.3, 1406.0] | -0.3 [-0.4, -0.2] % | -0.2 [-0.3, -0.1] % | -0.0 [-0.2, +0.0] % | 1124 | 1044 |
| B10-F | A-F | 941.6 [940.3, 942.1] | 779.3 [778.6, 788.9] | +0.2 [+0.2, +0.3] % | -0.1 [-1.3, +0.3] % | +0.3 [+0.0, +1.6] % | 702 | 580 |
| B10-Z | A-Z | 1127.6 [1124.2, 1131.3] | 966.4 [964.1, 966.9] | -0.2 [-0.5, -0.0] % | -0.6 [-0.8, -0.2] % | +0.5 [+0.1, +0.6] % | 839 | 718 |
| O4-HFC | - | 1238.8 [1237.9, 1239.5] | 1143.9 [1140.5, 1144.5] | - | - | - | 927 | 855 |
| O4-HZY | - | 1510.0 [1508.2, 1512.1] | 1401.5 [1399.9, 1402.9] | - | - | - | 1127 | 1046 |
| A-F | - | 943.4 [943.1, 944.8] | 778.8 [777.8, 781.0] | - | - | - | 701 | 579 |
| A-Z | - | 1125.6 [1124.1, 1126.2] | 959.5 [958.2, 963.4] | - | - | - | 834 | 712 |
