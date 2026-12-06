# Order after a burst and time chunking on MI300X (set amd_qc, jobs 589175 and 596051-596053)

Question: do the two schedule levers that work through the time after a burst (order, chunking) change the time of fixed work on MI300X?
Arms (quota mode: every CU does its own share of each phase):
- O4-HCF / O4-HFC: four ~100 ms MFMA bursts on 304 CUs, each followed by ~100 ms of copy (C) and ~100 ms of FMA (F) in either order (HCF: copy in the time right after the burst).
- O4-HYZ / O4-HZY: the same with the HBM GEMV (Y) and the L2 GEMV (Z).
- A-X / B10-X (X = F, Z): ~600 ms of MFMA then ~300 ms of X (A), or the same work in 60 chunks of (MFMA, X) (B10).
  Quota-mode F and Z run slower than the pool rates that set the quotas (`schedule_corunner.md`, calibration), so these phases are longer than the nominal ms.

Gain = time of the second arm / time of the first arm - 1 (positive = the first arm is faster). Cap-attributable part = (1 + urand gain) / (1 + zero gain) - 1.
Script: `cd analysis && LM_DATA=../data JOB_AMD_QC=589175,596051,596052,596053 python ../amd/analysis/schedule_amd.py qc`.
B200 counterpart: `results/schedule_light_corunner.md` (qo), `results/schedule_gemv.md` (qgo, qgt), `results/schedule_shared_pools.md` (qt).
Hardware: two MI300X (gfx942, 304 CUs in 8 XCDs of 38, 750 W cap), hosts k002-004-v4 (3 jobs) and k002-004-v6 (1 job) of the `mi3001x` partition, ROCm 7.2.0 (amdgpu driver 6.16.13).
Kernel: `amd/kernel/schedule.hip`, configs: `amd/harness/configs_amd.py`. hr=none, 5 rounds per job, urand/zero pairs. 320 rows (4 jobs x 80), all with reset_ok and no placement errors.
**Two GPUs.** Each gain cell is median [min, max] over all 20 rounds; "cap part per GPU" is the median of each GPU (v4 / v6), "claim" = the same sign on both GPUs and beyond 1 %. No arm is claimable. Zero data is not a clean no-cap control at 304 CUs (see `schedule_corunner.md`).

## Findings

1. **Order does not matter.** O4-HCF is 0.7 % slower than O4-HFC (urand), -0.4 % with zero; cap-attributable part -0.3 %.
   O4-HYZ against O4-HZY: -0.2 % (urand), -0.2 % (zero), cap-attributable part 0.0 % (v4 -0.0 %, v6 +0.7 %).
   On B200 the same arms gave a cap part of +0.95 % (HCF) and +1.49 % (HYZ), because the clock stays low for ~100 ms after a burst. MI300X has no such slow time (`light_after_burst.md`, `gemv_after_burst.md`), so there is nothing for the order to use.
2. **Time chunking does not matter.** B10-F against A-F: +0.2 % (urand), -0.1 % (zero), cap part +0.3 %. B10-Z against A-Z: -0.2 % (urand), -0.7 % (zero), cap part +0.5 % (v4 +0.5 %, v6 -1.4 %: the sign differs).
   On B200, B10-Z gave a cap part of +4.9 %. On MI300X the clock follows the load within 1 ms, so a 10 ms MFMA chunk runs at the same clock as a long burst.
3. **Phase boundaries are cheap.** 60 chunks (120 phase boundaries) cost at most 0.2 % in the median (B10-Z, urand), about 2 ms in total.


| arm | vs | urand ms | zero ms | urand gain | zero gain | cap-attributable | cap part per GPU (median) | claim | urand J | zero J |
|---|---|---|---|---|---|---|---|---|---|---|
| O4-HCF | O4-HFC | 1249.3 [1247.3, 1269.0] | 1150.1 [1146.9, 1163.3] | -0.7 [-0.9, -0.5] % | -0.4 [-0.9, -0.1] % | -0.3 [-0.7, +0.1] % | -0.2 / -0.5 % | no | 933 | 860 |
| O4-HYZ | O4-HZY | 1517.1 [1512.3, 1548.5] | 1406.9 [1402.3, 1447.8] | -0.2 [-0.4, +0.1] % | -0.2 [-1.3, +0.0] % | +0.0 [-0.3, +1.4] % | -0.0 / +0.7 % | no | 1126 | 1046 |
| B10-F | A-F | 942.4 [940.3, 960.3] | 779.9 [778.3, 788.9] | +0.2 [-0.2, +0.5] % | -0.1 [-1.3, +0.6] % | +0.3 [-0.5, +1.6] % | +0.3 / -0.0 % | no | 703 | 580 |
| B10-Z | A-Z | 1130.7 [1124.2, 1152.6] | 967.2 [964.1, 969.9] | -0.2 [-1.3, +0.5] % | -0.7 [-1.0, +2.4] % | +0.5 [-3.6, +1.1] % | +0.5 / -1.4 % | no | 840 | 719 |
| O4-HFC | - | 1240.1 [1237.9, 1260.6] | 1144.4 [1140.5, 1158.5] | - | - | - | - | - | 928 | 856 |
| O4-HZY | - | 1512.8 [1508.2, 1550.4] | 1404.5 [1399.9, 1435.3] | - | - | - | - | - | 1129 | 1048 |
| A-F | - | 944.4 [943.1, 962.8] | 779.2 [777.8, 787.0] | - | - | - | - | - | 702 | 580 |
| A-Z | - | 1127.3 [1124.1, 1157.4] | 960.5 [957.7, 992.6] | - | - | - | - | - | 835 | 713 |
