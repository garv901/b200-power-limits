# MFMA burst vs CU count on MI300X (set amd_l1, job 582173)

Question: how do clock and MFMA speed change with the number of CUs that run MFMA (152-304, spread evenly over the 8 XCDs), and does placement on fewer XCDs matter?
Script: `cd analysis && JOB_AMD_L1=582173 LM_DATA=../data python ../amd/analysis/amd_results.py l1`. B200 counterpart: `results/thresholds_by_sm_count.md`, `results/mma_per_cycle_by_sm_count.md`.
Hardware: one MI300X (gfx942, 304 CUs in 8 XCDs of 38, 750 W cap), host k002-004-v5 of the `mi3001x` partition, ROCm 7.2.0 (amdgpu driver 6.16.13). Kernel: `amd/kernel/burst.hip`, configs: `amd/harness/configs_amd.py`.
Clock = `clock64` (shader clock) / `wall_clock64` (100 MHz), median over all CUs that run. The smoke set checked that `clock64` counts the shader clock: ruler FMA per us / clock64 MHz = 0.1171 in every condition.
PPT = the `PPT_RESIDENCY_ACC` counter of `gpu_metrics` (v1.9) moved in that 1 ms sample. It is the analogue of the NVML 0x4 reason bit. Firmware power and clock in `gpu_metrics` are ~100 ms averages, so the time courses use `clock64` only.
**Single GPU.** These tables come from one job on one GPU (job 582173), so each cell is that GPU's median over events and [min, max] is the same value. Jobs 582174-582176 (two more GPUs) ran with the same configs; adding them to `JOB_AMD_*` turns the cells into median [min, max] over GPUs.

## Findings

1. **Strong diminishing returns with random data.** 152 CUs give 489 TFLOP/s at 1764 MHz, 304 CUs give 753 TFLOP/s at 1374 MHz: twice the CUs give 1.54x the speed.
   Half the CUs reach 65% of the full-chip speed (B200: 112 of 148 SMs reach 85%).
2. **Each 24 more CUs cost ~65 MHz with random data**, nearly linearly from 152 to 304 CUs. The clock reaches its level within 20 ms and then stays flat to 480 ms.
3. **Zero data caps from ~200 CUs on.** At 152-176 CUs zero data runs at ~2060 MHz with no PPT samples; from 200-224 CUs the PPT counter moves and the clock falls to 1788 MHz at 304 CUs.
4. **Concentrating CUs on fewer XCDs is worse.** 152 CUs on XCDs 0-3 (38 per XCD) give 407 TFLOP/s at 1418 MHz, against 489 TFLOP/s at 1764 MHz on all 8 XCDs (19 per XCD).
   The 4-XCD clock also keeps falling after 50 ms (1700 -> 1418 MHz) while the PPT share stays low (0.08), so a limit other than the package power (PPT) sets it,
   perhaps per-XCD current or temperature; this set does not separate them.
5. **Odd XCDs run slower than even XCDs**: by 7-35 MHz at 152 CUs and by 50-85 MHz at 304 CUs (per-XCD table). The XCD is a clock domain.


## One 500 ms burst after reset vs CU count (set amd_l1, 1 GPUs (k002-004-v5))

| CUs | XCDs | data | TFLOP/s | TFLOP/s per CU | clock 0-1 ms | clock 2-10 ms | clock 20-50 ms | clock 100-200 ms | clock 420-480 ms | PPT share | events |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 152 | 0.1.2.3 | urand | 407 [407, 407] | 2.68 [2.68, 2.68] | 1787 [1787, 1787] | 1646 [1646, 1646] | 1700 [1700, 1700] | 1461 [1461, 1461] | 1418 [1418, 1418] | 0.08 [0.08, 0.08] | 4 |
| 152 | 0.1.2.3 | zero | 556 [556, 556] | 3.66 [3.66, 3.66] | 2032 [2032, 2032] | 2030 [2030, 2030] | 2027 [2027, 2027] | 2026 [2026, 2026] | 1998 [1998, 1998] | 0.00 [0.00, 0.00] | 4 |
| 152 | all | urand | 489 [489, 489] | 3.22 [3.22, 3.22] | 2007 [2007, 2007] | 1715 [1715, 1715] | 1772 [1772, 1772] | 1768 [1768, 1768] | 1764 [1764, 1764] | 0.45 [0.45, 0.45] | 4 |
| 152 | all | zero | 572 [572, 572] | 3.77 [3.77, 3.77] | 2063 [2063, 2063] | 2063 [2063, 2063] | 2063 [2063, 2063] | 2064 [2064, 2064] | 2064 [2064, 2064] | 0.00 [0.00, 0.00] | 4 |
| 176 | all | urand | 543 [543, 543] | 3.08 [3.08, 3.08] | 1699 [1699, 1699] | 1629 [1629, 1629] | 1704 [1704, 1704] | 1703 [1703, 1703] | 1697 [1697, 1697] | 0.47 [0.47, 0.47] | 4 |
| 176 | all | zero | 660 [660, 660] | 3.75 [3.75, 3.75] | 2060 [2060, 2060] | 2048 [2048, 2048] | 2060 [2060, 2060] | 2060 [2060, 2060] | 2059 [2059, 2059] | 0.01 [0.01, 0.01] | 4 |
| 200 | all | urand | 593 [593, 593] | 2.96 [2.96, 2.96] | 1506 [1506, 1506] | 1555 [1555, 1555] | 1632 [1632, 1632] | 1645 [1645, 1645] | 1636 [1636, 1636] | 0.46 [0.46, 0.46] | 4 |
| 200 | all | zero | 745 [745, 745] | 3.72 [3.72, 3.72] | 2053 [2053, 2053] | 1978 [1978, 1978] | 2052 [2052, 2052] | 2050 [2050, 2050] | 2043 [2043, 2043] | 0.37 [0.37, 0.37] | 4 |
| 224 | all | urand | 635 [635, 635] | 2.83 [2.83, 2.83] | 1413 [1413, 1413] | 1493 [1493, 1493] | 1575 [1575, 1575] | 1572 [1572, 1572] | 1571 [1571, 1571] | 0.47 [0.47, 0.47] | 4 |
| 224 | all | zero | 807 [807, 807] | 3.60 [3.60, 3.60] | 2044 [2044, 2044] | 1924 [1924, 1924] | 1989 [1989, 1989] | 1981 [1981, 1981] | 1973 [1973, 1973] | 0.46 [0.46, 0.46] | 4 |
| 248 | all | urand | 673 [673, 673] | 2.71 [2.71, 2.71] | 1360 [1360, 1360] | 1429 [1429, 1429] | 1510 [1510, 1510] | 1512 [1512, 1512] | 1506 [1506, 1506] | 0.46 [0.46, 0.46] | 4 |
| 248 | all | zero | 866 [866, 866] | 3.49 [3.49, 3.49] | 2043 [2043, 2043] | 1865 [1865, 1865] | 1926 [1926, 1926] | 1926 [1926, 1926] | 1920 [1920, 1920] | 0.45 [0.45, 0.45] | 4 |
| 272 | all | urand | 708 [708, 708] | 2.60 [2.60, 2.60] | 1280 [1280, 1280] | 1377 [1377, 1377] | 1444 [1444, 1444] | 1448 [1448, 1448] | 1448 [1448, 1448] | 0.46 [0.46, 0.46] | 4 |
| 272 | all | zero | 921 [921, 921] | 3.39 [3.39, 3.39] | 2042 [2042, 2042] | 1810 [1810, 1810] | 1869 [1869, 1869] | 1867 [1867, 1867] | 1857 [1857, 1857] | 0.44 [0.44, 0.44] | 4 |
| 304 | all | urand | 753 [753, 753] | 2.48 [2.48, 2.48] | 1211 [1211, 1211] | 1307 [1307, 1307] | 1369 [1369, 1369] | 1374 [1374, 1374] | 1374 [1374, 1374] | 0.46 [0.46, 0.46] | 4 |
| 304 | all | zero | 991 [991, 991] | 3.26 [3.26, 3.26] | 2031 [2031, 2031] | 1752 [1752, 1752] | 1801 [1801, 1801] | 1795 [1795, 1795] | 1788 [1788, 1788] | 0.46 [0.46, 0.46] | 4 |

## Clock per XCD, 420-480 ms of the burst (urand; MHz, clock64 median over the CUs of each XCD)

| CUs | XCDs | XCD 0 | XCD 1 | XCD 2 | XCD 3 | XCD 4 | XCD 5 | XCD 6 | XCD 7 |
|---|---|---|---|---|---|---|---|---|---|
| 152 | 0.1.2.3 | 1416 [1416, 1416] | 1362 [1362, 1362] | 1471 [1471, 1471] | 1418 [1418, 1418] | n/a | n/a | n/a | n/a |
| 152 | all | 1777 [1777, 1777] | 1742 [1742, 1742] | 1765 [1765, 1765] | 1758 [1758, 1758] | 1773 [1773, 1773] | 1747 [1747, 1747] | 1765 [1765, 1765] | 1736 [1736, 1736] |
| 176 | all | 1707 [1707, 1707] | 1669 [1669, 1669] | 1704 [1704, 1704] | 1685 [1685, 1685] | 1699 [1699, 1699] | 1672 [1672, 1672] | 1699 [1699, 1699] | 1659 [1659, 1659] |
| 200 | all | 1640 [1640, 1640] | 1600 [1600, 1600] | 1643 [1643, 1643] | 1618 [1618, 1618] | 1638 [1638, 1638] | 1606 [1606, 1606] | 1642 [1642, 1642] | 1589 [1589, 1589] |
| 224 | all | 1579 [1579, 1579] | 1529 [1529, 1529] | 1573 [1573, 1573] | 1545 [1545, 1545] | 1579 [1579, 1579] | 1530 [1530, 1530] | 1573 [1573, 1573] | 1523 [1523, 1523] |
| 248 | all | 1512 [1512, 1512] | 1460 [1460, 1460] | 1511 [1511, 1511] | 1475 [1475, 1475] | 1520 [1520, 1520] | 1461 [1461, 1461] | 1508 [1508, 1508] | 1445 [1445, 1445] |
| 272 | all | 1449 [1449, 1449] | 1397 [1397, 1397] | 1469 [1469, 1469] | 1413 [1413, 1413] | 1461 [1461, 1461] | 1395 [1395, 1395] | 1449 [1449, 1449] | 1385 [1385, 1385] |
| 304 | all | 1374 [1374, 1374] | 1325 [1325, 1325] | 1399 [1399, 1399] | 1344 [1344, 1344] | 1404 [1404, 1404] | 1327 [1327, 1327] | 1376 [1376, 1376] | 1319 [1319, 1319] |

With xcds=0.1.2.3 the CUs of XCDs 4-7 do not run (no clock sample: n/a).
