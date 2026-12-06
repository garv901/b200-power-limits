# CU split with a light co-runner on MI300X (set amd_qk, jobs 589175, 596051-596053, 596084, 596085; calibration amd_qs, job 585105)

Question: MFMA work and light work X are fixed. Is it faster to run them at the same time on split CUs than one after the other, and is any of the gain from the power cap?
X: F (FMA chain), P (pointer chase), C (HBM copy), Y (GEMV, 8 GB W in HBM), Z (GEMV, 2 MB W in L2), X (GEMV, 64 MB W in the Infinity Cache).
Arms (shared pools of ~600 ms of MFMA and ~300 ms of X on 304 rested CUs; both groups drain both pools, so the split balances itself):
- Ap-X: all 304 CUs run MFMA, then X (the reference).
- S<n>-X: n CUs (spread evenly over the 8 XCDs) start on MFMA, the other 304 - n start on X; when a pool is empty, its group moves to the other pool.
- H4-X: the same with whole XCDs: XCDs 0-3 start on MFMA, XCDs 4-7 on X (new on MI300X).

Gain = time of Ap-X / time of the arm - 1 (positive = faster). Cap-attributable part = (1 + urand gain) / (1 + zero gain) - 1, as on B200.
Script: `cd analysis && LM_DATA=../data JOB_AMD_QK=589175,596051,596052,596053,596084,596085 python ../amd/analysis/schedule_amd.py qk` (calibration: `JOB_AMD_QS=585105 python ../amd/analysis/schedule_smoke_amd.py`).
B200 counterpart: `results/schedule_light_corunner.md` (qk: F, P, C), `results/schedule_gemv.md` (qgk: Y, Z), `results/schedule_shared_pools.md` (qt: C).
Hardware: four MI300X (gfx942, 304 CUs in 8 XCDs of 38, 750 W cap) of the `mi3001x` partition: k002-004-v4 (jobs 589175, 596051, 596053), v6 (596052), v1 (596084), v5 (596085) (calibration: k002-004-v7), ROCm 7.2.0 (amdgpu driver 6.16.13).
Kernel: `amd/kernel/schedule.hip` (port of `kernel/schedule.cu`), configs: `amd/harness/configs_amd.py`. hr=none, 5 rounds per job, urand/zero pairs. 1800 rows (6 jobs x 300), all with reset_ok, no placement errors, all pools empty at the end.
**Four GPUs.** Six jobs ran on four GPUs (three on v4, one each on v1, v5 and v6). Each gain cell is median [min, max] over all 30 rounds.
"cap part per GPU" is the median of each GPU (v1 / v4 / v5 / v6), and "claim" is the B200 rule: the same sign on all GPUs and beyond 1 %.

**Zero data is not a clean no-cap control on MI300X.** At 304 CUs, MFMA with zero data runs at ~1874 MHz, not at the ~2090 MHz of an uncapped GPU (see `thresholds_by_cu_count.md`: zero data caps from ~200-224 CUs).
So the zero arms also gain when the MFMA runs on fewer CUs, and the cap-attributable part below is a lower bound on the cap effect, not the cap effect itself.

## Findings

1. **A CU split with a memory-bound co-runner is much faster than the sequence.** Best arm with random data:
   X (Infinity Cache GEMV) S248 +23.3 %, C (copy) S248 +15.2 %, Y (HBM GEMV) S248 +12.0 % (S200 +11.9 %), Z (L2 GEMV) S200 +11.4 %. All four GPUs agree.
   Energy falls with time (S248-X 540 J, Ap-X 664 J): the board stays at the cap in all arms, so energy is about time x 750 W.
2. **This gain is overlap, not a higher clock.** The zero gain is larger than the urand gain in every split arm of C, Y, Z and X, so the cap-attributable part is negative (-0.2 to -5.7 %).
   The negative cap part is claimable (same sign on all four GPUs, beyond 1 %) in 12 of these 16 arms (all S arms but S248-Z, and H4-Z).
   - The MFMA clock in the split is lower, not higher: ~1170-1210 MHz next to C or Y, against 1373 MHz for MFMA alone on 304 CUs. The memory co-runner takes part of the 750 W.
   - The memory side runs at the GPU's slow memory-bound clock (Y alone: ~1250 MHz), so MFMA work and memory streaming fill each other's idle units.
   - B200 agrees for C and Y (overlap, negative cap part). B200 differs for Z: there, S96-Z has a cap part of +5.9 %; here, Z behaves like Y.
3. **No gain with compute co-runners (F, P).** On B200, S112-F and S112-P gave +6 % with a cap part of +6.6 % / +7.4 %.
   - F: all arms within -0.1 to +0.5 % (urand); cap-attributable part +0.2 to +0.9 %, below the 1 % claim limit, and not of one sign on all GPUs.
     The F chain is not low-power on MI300X: with F on the other 152 CUs, the MFMA clock on 152 CUs is ~1490 MHz, against 1787 MHz for 152 CUs with the rest idle.
   - P: +0.9 to +2.8 % (urand), +0.9 to +4.2 % (zero); cap-attributable part -1.4 to +0.0 % (only S152-P is claimable, and it is negative). With P on the other CUs the MFMA clock on 152 CUs is 1677 MHz.
   - In S200-F, S248-F and S200/S248-P, the X group did not finish its pool before the MFMA pool was empty (MFMA share of group 0 = 1.000), so those arms only shrink the MFMA phase to n CUs.
4. **A split by whole XCDs is worse than an even split.** H4-X (152 CUs on XCDs 0-3) against S152-X (152 CUs, 19 per XCD), urand:
   X +3.6 % against +18.3 %, Y +4.0 % against +9.9 %, C +6.3 % against +9.7 %; Z +10.4 % against +10.8 %, P and F the same.
   This matches `thresholds_by_cu_count.md`: MFMA on 4 XCDs runs slower than on all 8. Whether the memory co-runner on 4 XCDs also loses bandwidth was not measured.
5. **The best n depends on the co-runner.** n = 248 for C and X, 200-248 for Y, 152-200 for Z. The rate-vs-CU table below shows why Y needs few CUs: 152 CUs already stream HBM at the 304-CU rate.


## X = F

| arm | vs | urand ms | zero ms | urand gain | zero gain | cap-attributable | cap part per GPU (median) | claim | urand J | zero J |
|---|---|---|---|---|---|---|---|---|---|---|
| Ap-F | - | 886.0 [879.1, 900.0] | 725.7 [719.2, 737.4] | - | - | - | - | - | 663 | 543 |
| S152-F | Ap-F | 884.1 [876.6, 899.2] | 724.4 [720.8, 732.8] | +0.3 [+0.1, +0.4] % | -0.1 [-0.4, +0.8] % | +0.3 [-0.5, +0.7] % | -0.5 / +0.6 / +0.2 / +0.3 % | no | 662 | 542 |
| S200-F | Ap-F | 886.9 [877.9, 904.5] | 727.5 [721.3, 740.2] | -0.1 [-0.5, +0.2] % | -0.4 [-0.7, +0.0] % | +0.3 [-0.2, +0.6] % | +0.2 / +0.4 / +0.3 / +0.3 % | no | 664 | 544 |
| S248-F | Ap-F | 886.8 [879.5, 901.0] | 726.5 [720.7, 738.6] | -0.0 [-0.1, +0.1] % | -0.2 [-0.4, +0.4] % | +0.2 [-0.4, +0.5] % | +0.2 / +0.1 / +0.2 / +0.2 % | no | 664 | 543 |
| H4-F | Ap-F | 883.1 [873.3, 895.7] | 726.8 [720.9, 738.9] | +0.5 [+0.2, +0.8] % | -0.4 [-0.6, +0.5] % | +0.9 [-0.2, +1.1] % | -0.2 / +0.9 / +0.4 / +0.9 % | no | 661 | 544 |

| arm | data | g0 CUs | g0 phase ends ms | g0 clock MHz | g1 phase ends ms | g1 clock MHz | MFMA share g0 |
|---|---|---|---|---|---|---|---|
| Ap-F | urand | 304 | 586/886 | 1371/1700 | - | - | 1.000 |
| Ap-F | zero | 304 | 426/726 | 1867/1702 | - | - | 1.000 |
| S152-F | urand | 152 | 884/884 | 1480/1454 | 673/884 | 1514/1367 | 0.819 |
| S152-F | zero | 152 | 724/724 | 1793/1904 | 570/724 | 1777/1860 | 0.820 |
| S200-F | urand | 200 | 830/887 | 1459/1657 | 887/887 | 1472/1794 | 1.000 |
| S200-F | zero | 200 | 670/728 | 1803/1653 | 728/728 | 1791/1784 | 1.000 |
| S248-F | urand | 248 | 693/887 | 1418/1694 | 887/887 | 1477/1796 | 1.000 |
| S248-F | zero | 248 | 532/726 | 1832/1693 | 726/726 | 1795/1791 | 1.000 |
| H4-F | urand | 152 | 883/883 | 1451/1462 | 636/883 | 1601/1365 | 0.793 |
| H4-F | zero | 152 | 727/727 | 1805/1909 | 578/727 | 1764/1860 | 0.826 |

## X = P

| arm | vs | urand ms | zero ms | urand gain | zero gain | cap-attributable | cap part per GPU (median) | claim | urand J | zero J |
|---|---|---|---|---|---|---|---|---|---|---|
| Ap-P | - | 880.6 [876.4, 892.8] | 720.9 [715.8, 726.7] | - | - | - | - | - | 589 | 466 |
| S152-P | Ap-P | 859.6 [852.4, 870.9] | 689.3 [687.5, 697.9] | +2.7 [+1.6, +3.2] % | +4.2 [+4.0, +4.8] % | -1.4 [-2.5, -1.3] % | -2.4 / -1.4 / -2.1 / -1.4 % | yes | 643 | 506 |
| S200-P | Ap-P | 863.9 [856.1, 874.2] | 697.4 [693.9, 708.1] | +2.2 [+1.3, +2.4] % | +3.1 [+2.6, +3.8] % | -1.0 [-1.4, -0.6] % | -1.3 / -0.9 / -1.1 / -1.1 % | no | 625 | 499 |
| S248-P | Ap-P | 873.3 [867.1, 884.0] | 713.8 [709.8, 721.5] | +0.9 [+0.5, +1.1] % | +0.9 [+0.5, +1.4] % | +0.0 [-0.5, +0.6] % | -0.1 / +0.1 / -0.1 / +0.1 % | no | 605 | 484 |
| H4-P | Ap-P | 858.5 [852.4, 869.6] | 693.8 [692.2, 700.6] | +2.8 [+1.9, +3.3] % | +3.6 [+3.3, +4.1] % | -0.7 [-1.6, -0.4] % | -1.4 / -0.7 / -1.6 / -0.5 % | no | 620 | 501 |

| arm | data | g0 CUs | g0 phase ends ms | g0 clock MHz | g1 phase ends ms | g1 clock MHz | MFMA share g0 |
|---|---|---|---|---|---|---|---|
| Ap-P | urand | 304 | 586/881 | 1371/2088 | - | - | 1.000 |
| Ap-P | zero | 304 | 427/721 | 1867/2090 | - | - | 1.000 |
| S152-P | urand | 152 | 860/860 | 1659/1452 | 739/860 | 1707/1368 | 0.898 |
| S152-P | zero | 152 | 689/689 | 2022/1874 | 590/689 | 2054/1838 | 0.884 |
| S200-P | urand | 200 | 771/864 | 1569/2084 | 864/864 | 1625/2094 | 1.000 |
| S200-P | zero | 200 | 607/697 | 1976/2090 | 697/697 | 1991/2093 | 1.000 |
| S248-P | urand | 248 | 671/873 | 1466/2087 | 873/873 | 1610/2095 | 1.000 |
| S248-P | zero | 248 | 510/714 | 1902/2090 | 714/714 | 1956/2094 | 1.000 |
| H4-P | urand | 152 | 859/859 | 1465/1465 | 601/859 | 2050/1364 | 0.781 |
| H4-P | zero | 152 | 694/694 | 1994/1882 | 585/694 | 2091/1842 | 0.873 |

## X = C

| arm | vs | urand ms | zero ms | urand gain | zero gain | cap-attributable | cap part per GPU (median) | claim | urand J | zero J |
|---|---|---|---|---|---|---|---|---|---|---|
| Ap-C | - | 885.2 [874.4, 898.2] | 722.9 [715.2, 735.4] | - | - | - | - | - | 663 | 541 |
| S152-C | Ap-C | 806.2 [797.0, 820.0] | 645.3 [635.2, 656.2] | +9.7 [+9.2, +10.0] % | +12.1 [+11.1, +13.1] % | -2.2 [-2.9, -1.2] % | -2.0 / -2.3 / -2.3 / -2.2 % | yes | 603 | 482 |
| S200-C | Ap-C | 786.8 [778.9, 797.9] | 620.3 [609.7, 628.0] | +12.5 [+12.0, +12.8] % | +16.6 [+15.7, +17.6] % | -3.6 [-4.4, -2.8] % | -3.9 / -3.7 / -3.5 / -3.0 % | yes | 590 | 464 |
| S248-C | Ap-C | 768.4 [759.2, 795.3] | 603.0 [596.8, 612.7] | +15.2 [+12.8, +16.1] % | +19.9 [+18.8, +20.8] % | -4.0 [-5.2, -3.3] % | -4.2 / -3.8 / -4.9 / -5.1 % | yes | 575 | 451 |
| H4-C | Ap-C | 833.5 [819.5, 848.5] | 675.8 [665.2, 687.6] | +6.3 [+5.4, +7.0] % | +7.0 [+5.8, +7.7] % | -0.7 [-1.2, -0.1] % | -0.7 / -0.7 / -1.2 / -0.1 % | no | 624 | 505 |

| arm | data | g0 CUs | g0 phase ends ms | g0 clock MHz | g1 phase ends ms | g1 clock MHz | MFMA share g0 |
|---|---|---|---|---|---|---|---|
| Ap-C | urand | 304 | 588/885 | 1370/1279 | - | - | 1.000 |
| Ap-C | zero | 304 | 426/723 | 1867/1312 | - | - | 1.000 |
| S152-C | urand | 152 | 806/806 | 1205/1443 | 353/806 | 1012/1363 | 0.612 |
| S152-C | zero | 152 | 645/645 | 1546/1884 | 327/645 | 1261/1839 | 0.630 |
| S200-C | urand | 200 | 787/787 | 1177/1437 | 392/787 | 994/1364 | 0.769 |
| S200-C | zero | 200 | 620/620 | 1513/1884 | 347/620 | 1257/1838 | 0.781 |
| S248-C | urand | 248 | 768/768 | 1200/1462 | 585/768 | 1144/1367 | 0.940 |
| S248-C | zero | 248 | 603/603 | 1547/1907 | 512/603 | 1484/1856 | 0.960 |
| H4-C | urand | 152 | 834/834 | 1255/1460 | 431/834 | 1235/1365 | 0.654 |
| H4-C | zero | 152 | 676/676 | 1541/1877 | 384/676 | 1327/1835 | 0.656 |

## X = Y

| arm | vs | urand ms | zero ms | urand gain | zero gain | cap-attributable | cap part per GPU (median) | claim | urand J | zero J |
|---|---|---|---|---|---|---|---|---|---|---|
| Ap-Y | - | 890.4 [880.3, 904.1] | 728.5 [719.8, 740.3] | - | - | - | - | - | 667 | 545 |
| S152-Y | Ap-Y | 810.7 [800.3, 826.3] | 654.9 [647.4, 664.9] | +9.9 [+9.3, +10.2] % | +11.3 [+10.2, +11.5] % | -1.2 [-1.6, -0.5] % | -1.1 / -1.4 / -1.1 / -1.3 % | yes | 607 | 489 |
| S200-Y | Ap-Y | 793.5 [784.5, 815.4] | 643.6 [634.5, 659.6] | +11.9 [+10.7, +12.8] % | +13.1 [+12.2, +14.1] % | -1.1 [-1.4, -0.4] % | -1.0 / -1.0 / -1.2 / -1.4 % | yes | 595 | 481 |
| S248-Y | Ap-Y | 794.7 [783.7, 823.6] | 622.6 [616.5, 632.5] | +12.0 [+9.7, +12.9] % | +17.0 [+15.7, +17.4] % | -4.2 [-5.4, -3.7] % | -4.5 / -3.8 / -5.0 / -5.1 % | yes | 595 | 466 |
| H4-Y | Ap-Y | 855.1 [845.9, 871.1] | 694.2 [687.5, 705.0] | +4.0 [+3.6, +4.6] % | +4.7 [+4.0, +5.7] % | -0.6 [-1.5, -0.1] % | -1.4 / -0.2 / -0.9 / -0.5 % | no | 640 | 519 |

| arm | data | g0 CUs | g0 phase ends ms | g0 clock MHz | g1 phase ends ms | g1 clock MHz | MFMA share g0 |
|---|---|---|---|---|---|---|---|
| Ap-Y | urand | 304 | 586/890 | 1370/1252 | - | - | 1.000 |
| Ap-Y | zero | 304 | 425/728 | 1869/1253 | - | - | 1.000 |
| S152-Y | urand | 152 | 811/811 | 1202/1448 | 358/811 | 997/1364 | 0.611 |
| S152-Y | zero | 152 | 655/655 | 1456/1896 | 316/655 | 1036/1858 | 0.603 |
| S200-Y | urand | 200 | 793/793 | 1161/1452 | 388/793 | 952/1364 | 0.762 |
| S200-Y | zero | 200 | 644/644 | 1422/1898 | 345/644 | 1056/1857 | 0.761 |
| S248-Y | urand | 248 | 795/795 | 1164/1451 | 617/795 | 1106/1367 | 0.944 |
| S248-Y | zero | 248 | 623/623 | 1480/1905 | 503/623 | 1390/1859 | 0.948 |
| H4-Y | urand | 152 | 855/855 | 1200/1466 | 436/855 | 1095/1365 | 0.643 |
| H4-Y | zero | 152 | 694/694 | 1491/1892 | 398/694 | 1224/1837 | 0.655 |

## X = Z

| arm | vs | urand ms | zero ms | urand gain | zero gain | cap-attributable | cap part per GPU (median) | claim | urand J | zero J |
|---|---|---|---|---|---|---|---|---|---|---|
| Ap-Z | - | 876.3 [872.2, 888.5] | 716.3 [712.1, 768.3] | - | - | - | - | - | 656 | 536 |
| S152-Z | Ap-Z | 792.6 [787.0, 805.4] | 635.2 [631.0, 668.3] | +10.8 [+10.1, +11.0] % | +12.7 [+9.0, +18.5] % | -1.7 [-7.1, +1.0] % | -2.6 / -1.8 / -1.3 / -1.7 % | yes | 594 | 475 |
| S200-Z | Ap-Z | 788.7 [782.1, 802.3] | 629.4 [626.5, 638.3] | +11.4 [+10.7, +11.6] % | +13.6 [+13.0, +20.4] % | -2.1 [-8.0, -1.7] % | -6.5 / -1.9 / -2.3 / -2.4 % | yes | 591 | 471 |
| S248-Z | Ap-Z | 827.3 [821.6, 850.4] | 668.1 [664.4, 697.5] | +6.0 [+4.1, +6.3] % | +7.1 [+4.6, +12.8] % | -1.0 [-7.7, +1.1] % | -2.5 / -1.0 / -0.8 / -1.0 % | no | 619 | 499 |
| H4-Z | Ap-Z | 794.9 [785.7, 807.8] | 638.2 [628.8, 666.9] | +10.4 [+9.9, +11.1] % | +12.3 [+9.3, +18.8] % | -1.8 [-7.5, +0.6] % | -2.9 / -1.8 / -1.9 / -1.2 % | yes | 595 | 477 |

| arm | data | g0 CUs | g0 phase ends ms | g0 clock MHz | g1 phase ends ms | g1 clock MHz | MFMA share g0 |
|---|---|---|---|---|---|---|---|
| Ap-Z | urand | 304 | 586/876 | 1371/1813 | - | - | 1.000 |
| Ap-Z | zero | 304 | 427/716 | 1867/1826 | - | - | 1.000 |
| S152-Z | urand | 152 | 793/793 | 1428/1453 | 453/793 | 1475/1366 | 0.709 |
| S152-Z | zero | 152 | 635/635 | 1778/1895 | 388/635 | 1723/1862 | 0.710 |
| S200-Z | urand | 200 | 789/789 | 1419/1465 | 654/789 | 1429/1367 | 0.920 |
| S200-Z | zero | 200 | 629/629 | 1770/1902 | 535/629 | 1756/1862 | 0.923 |
| S248-Z | urand | 248 | 701/827 | 1401/1818 | 827/827 | 1467/1892 | 1.000 |
| S248-Z | zero | 248 | 542/668 | 1798/1827 | 668/668 | 1806/1896 | 1.000 |
| H4-Z | urand | 152 | 795/795 | 1424/1465 | 450/795 | 1511/1366 | 0.706 |
| H4-Z | zero | 152 | 638/638 | 1794/1898 | 398/638 | 1695/1860 | 0.719 |

## X = X

| arm | vs | urand ms | zero ms | urand gain | zero gain | cap-attributable | cap part per GPU (median) | claim | urand J | zero J |
|---|---|---|---|---|---|---|---|---|---|---|
| Ap-X | - | 886.5 [881.4, 897.3] | 725.3 [721.5, 731.4] | - | - | - | - | - | 664 | 542 |
| S152-X | Ap-X | 748.5 [743.2, 766.2] | 599.8 [595.2, 606.8] | +18.3 [+17.1, +18.9] % | +21.0 [+20.4, +21.8] % | -2.2 [-2.9, -1.7] % | -2.2 / -2.2 / -2.5 / -2.8 % | yes | 561 | 448 |
| S200-X | Ap-X | 740.0 [731.7, 751.4] | 574.7 [570.7, 582.3] | +19.5 [+18.4, +21.5] % | +26.2 [+24.9, +27.2] % | -5.6 [-6.1, -3.3] % | -3.5 / -5.7 / -3.8 / -3.9 % | yes | 554 | 430 |
| S248-X | Ap-X | 721.9 [710.8, 742.0] | 576.0 [570.8, 586.5] | +23.3 [+20.0, +24.2] % | +25.9 [+24.4, +27.2] % | -1.8 [-4.9, -1.3] % | -1.3 / -1.8 / -1.9 / -1.8 % | yes | 540 | 430 |
| H4-X | Ap-X | 858.6 [850.8, 867.3] | 686.2 [681.1, 715.4] | +3.6 [+2.7, +3.9] % | +5.4 [+2.2, +6.8] % | -1.8 [-2.7, +1.1] % | +0.5 / -2.2 / +0.5 / +1.0 % | no | 643 | 513 |

| arm | data | g0 CUs | g0 phase ends ms | g0 clock MHz | g1 phase ends ms | g1 clock MHz | MFMA share g0 |
|---|---|---|---|---|---|---|---|
| Ap-X | urand | 304 | 586/886 | 1371/1941 | - | - | 1.000 |
| Ap-X | zero | 304 | 427/725 | 1868/1946 | - | - | 1.000 |
| S152-X | urand | 152 | 749/749 | 1286/1450 | 286/749 | 1167/1364 | 0.605 |
| S152-X | zero | 152 | 600/600 | 1681/1873 | 285/600 | 1513/1837 | 0.636 |
| S200-X | urand | 200 | 740/740 | 1265/1451 | 359/740 | 1158/1364 | 0.776 |
| S200-X | zero | 200 | 575/575 | 1641/1881 | 301/575 | 1472/1836 | 0.783 |
| S248-X | urand | 248 | 722/722 | 1318/1453 | 615/722 | 1310/1367 | 0.967 |
| S248-X | zero | 248 | 576/576 | 1628/1878 | 494/576 | 1595/1831 | 0.965 |
| H4-X | urand | 152 | 859/859 | 1457/1464 | 592/859 | 1692/1365 | 0.775 |
| H4-X | zero | 152 | 686/686 | 1811/1884 | 496/686 | 1824/1839 | 0.782 |

## Calibration (amd_qs, job 585105, host k002-004-v7)

Quota and pool rates of each light kind alone set `HQ` and `Q100` in `configs_amd.py`; the main set uses the pool-mode rates.

### Pool rate vs CU count (the other CUs idle): work per ms of the whole GPU, relative to 304 CUs

| X | CUs | ms | rate / rate at 304 | clock MHz |
|---|---|---|---|---|
| H | 152 | 138.7 | 0.675 | 1787 |
| H | 248 | 103.4 | 0.905 | 1480 |
| H | 304 | 93.6 | 1.000 | 1356 |
| F | 152 | 608.2 | 0.609 | 2052 |
| F | 248 | 425.7 | 0.871 | 1806 |
| F | 304 | 370.6 | 1.000 | 1697 |
| Y | 152 | 100.3 | 1.026 | 1291 |
| Y | 248 | 102.5 | 1.004 | 1282 |
| Y | 304 | 102.9 | 1.000 | 1286 |
| Z | 152 | 105.6 | 0.921 | 1978 |
| Z | 248 | 96.1 | 1.012 | 1861 |
| Z | 304 | 97.3 | 1.000 | 1843 |

