# CU split with a light co-runner on MI300X (set amd_qk, jobs 589175 and 596051-596053; calibration amd_qs, job 585105)

Question: MFMA work and light work X are fixed. Is it faster to run them at the same time on split CUs than one after the other, and is any of the gain from the power cap?
X: F (FMA chain), P (pointer chase), C (HBM copy), Y (GEMV, 8 GB W in HBM), Z (GEMV, 2 MB W in L2), X (GEMV, 64 MB W in the Infinity Cache).
Arms (shared pools of ~600 ms of MFMA and ~300 ms of X on 304 rested CUs; both groups drain both pools, so the split balances itself):
- Ap-X: all 304 CUs run MFMA, then X (the reference).
- S<n>-X: n CUs (spread evenly over the 8 XCDs) start on MFMA, the other 304 - n start on X; when a pool is empty, its group moves to the other pool.
- H4-X: the same with whole XCDs: XCDs 0-3 start on MFMA, XCDs 4-7 on X (new on MI300X).

Gain = time of Ap-X / time of the arm - 1 (positive = faster). Cap-attributable part = (1 + urand gain) / (1 + zero gain) - 1, as on B200.
Script: `cd analysis && LM_DATA=../data JOB_AMD_QK=589175,596051,596052,596053 python ../amd/analysis/schedule_amd.py qk` (calibration: `JOB_AMD_QS=585105 python ../amd/analysis/schedule_smoke_amd.py`).
B200 counterpart: `results/schedule_light_corunner.md` (qk: F, P, C), `results/schedule_gemv.md` (qgk: Y, Z), `results/schedule_shared_pools.md` (qt: C).
Hardware: two MI300X (gfx942, 304 CUs in 8 XCDs of 38, 750 W cap), hosts k002-004-v4 (jobs 589175, 596051, 596053) and k002-004-v6 (job 596052) of the `mi3001x` partition (calibration: k002-004-v7), ROCm 7.2.0 (amdgpu driver 6.16.13).
Kernel: `amd/kernel/schedule.hip` (port of `kernel/schedule.cu`), configs: `amd/harness/configs_amd.py`. hr=none, 5 rounds per job, urand/zero pairs. 1200 rows (4 jobs x 300), all with reset_ok, no placement errors, all pools empty at the end.
**Two GPUs.** The 4 jobs (ranks 0-3) ran on two GPUs: three on v4, one on v6. Each gain cell is median [min, max] over all 20 rounds.
"cap part per GPU" is the median of each GPU (v4 / v6), and "claim" is the B200 rule: the same sign on all GPUs and beyond 1 %. With two GPUs this rule is weaker than on B200 (4-7 boards).

**Zero data is not a clean no-cap control on MI300X.** At 304 CUs, MFMA with zero data runs at ~1874 MHz, not at the ~2090 MHz of an uncapped GPU (see `thresholds_by_cu_count.md`: zero data caps from ~200-224 CUs).
So the zero arms also gain when the MFMA runs on fewer CUs, and the cap-attributable part below is a lower bound on the cap effect, not the cap effect itself.

## Findings

1. **A CU split with a memory-bound co-runner is much faster than the sequence.** Best arm with random data:
   X (Infinity Cache GEMV) S248 +23.8 %, C (copy) S248 +15.2 %, Y (HBM GEMV) S248 +12.4 % (S200 +12.3 %), Z (L2 GEMV) S200 +11.4 %. Both GPUs agree.
   Energy falls with time (S248-X 534 J, Ap-X 660 J): the board stays at the cap in all arms, so energy is about time x 750 W.
2. **This gain is overlap, not a higher clock.** The zero gain is larger than the urand gain in every split arm of C, Y, Z and X, so the cap-attributable part is negative (-0.2 to -5.7 %).
   The negative cap part is claimable (same sign on both GPUs, beyond 1 %) in 12 of these 16 arms (all S arms but S248-Z, and H4-Z).
   - The MFMA clock in the split is lower, not higher: ~1170-1210 MHz next to C or Y, against 1373 MHz for MFMA alone on 304 CUs. The memory co-runner takes part of the 750 W.
   - The memory side runs at the GPU's slow memory-bound clock (Y alone: ~1250 MHz), so MFMA work and memory streaming fill each other's idle units.
   - B200 agrees for C and Y (overlap, negative cap part). B200 differs for Z: there, S96-Z has a cap part of +5.9 %; here, Z behaves like Y.
3. **No gain with compute co-runners (F, P).** On B200, S112-F and S112-P gave +6 % with a cap part of +6.6 % / +7.4 %.
   - F: all arms within -0.0 to +0.5 % (urand); cap-attributable part +0.1 to +0.9 %, below the 1 % claim limit on both GPUs.
     The F chain is not low-power on MI300X: with F on the other 152 CUs, the MFMA clock on 152 CUs is ~1490 MHz, against 1787 MHz for 152 CUs with the rest idle.
   - P: +1.0 to +2.8 % (urand), +0.9 to +4.2 % (zero); cap-attributable part -1.4 to +0.1 % (only S152-P is claimable, and it is negative). With P on the other CUs the MFMA clock on 152 CUs is 1677 MHz.
   - In S200-F, S248-F and S200/S248-P, the X group did not finish its pool before the MFMA pool was empty (MFMA share of group 0 = 1.000), so those arms only shrink the MFMA phase to n CUs.
4. **A split by whole XCDs is worse than an even split.** H4-X (152 CUs on XCDs 0-3) against S152-X (152 CUs, 19 per XCD), urand:
   X +3.7 % against +18.5 %, Y +4.2 % against +9.8 %, C +6.5 % against +9.7 %; Z +10.5 % against +10.8 %, P and F the same.
   This matches `thresholds_by_cu_count.md`: MFMA on 4 XCDs runs slower than on all 8. Whether the memory co-runner on 4 XCDs also loses bandwidth was not measured.
5. **The best n depends on the co-runner.** n = 248 for C and X, 200-248 for Y, 152-200 for Z. The rate-vs-CU table below shows why Y needs few CUs: 152 CUs already stream HBM at the 304-CU rate.


## X = F

| arm | vs | urand ms | zero ms | urand gain | zero gain | cap-attributable | cap part per GPU (median) | claim | urand J | zero J |
|---|---|---|---|---|---|---|---|---|---|---|
| Ap-F | - | 880.2 [879.1, 900.0] | 720.1 [719.2, 728.8] | - | - | - | - | - | 659 | 539 |
| S152-F | Ap-F | 877.2 [876.6, 899.2] | 721.8 [720.8, 729.9] | +0.3 [+0.1, +0.4] % | -0.2 [-0.4, +0.3] % | +0.5 [+0.1, +0.7] % | +0.6 / +0.3 % | no | 657 | 540 |
| S200-F | Ap-F | 880.5 [877.9, 904.5] | 723.5 [721.3, 732.3] | -0.0 [-0.5, +0.2] % | -0.4 [-0.7, +0.0] % | +0.4 [-0.2, +0.6] % | +0.4 / +0.3 % | no | 659 | 541 |
| S248-F | Ap-F | 880.4 [879.5, 901.0] | 721.5 [720.7, 730.4] | -0.0 [-0.1, +0.0] % | -0.2 [-0.4, +0.4] % | +0.1 [-0.4, +0.5] % | +0.1 / +0.2 % | no | 659 | 540 |
| H4-F | Ap-F | 876.1 [873.3, 895.7] | 723.4 [720.9, 731.8] | +0.5 [+0.4, +0.8] % | -0.4 [-0.6, +0.1] % | +0.9 [+0.4, +1.1] % | +0.9 / +0.9 % | no | 656 | 541 |

| arm | data | g0 CUs | g0 phase ends ms | g0 clock MHz | g1 phase ends ms | g1 clock MHz | MFMA share g0 |
|---|---|---|---|---|---|---|---|
| Ap-F | urand | 304 | 583/880 | 1371/1707 | - | - | 1.000 |
| Ap-F | zero | 304 | 423/720 | 1873/1712 | - | - | 1.000 |
| S152-F | urand | 152 | 877/877 | 1485/1460 | 667/877 | 1521/1369 | 0.819 |
| S152-F | zero | 152 | 722/722 | 1797/1908 | 569/722 | 1780/1862 | 0.820 |
| S200-F | urand | 200 | 824/881 | 1467/1664 | 881/881 | 1480/1808 | 1.000 |
| S200-F | zero | 200 | 667/723 | 1808/1653 | 723/723 | 1797/1792 | 1.000 |
| S248-F | urand | 248 | 688/880 | 1421/1703 | 880/880 | 1483/1806 | 1.000 |
| S248-F | zero | 248 | 529/721 | 1837/1707 | 721/721 | 1802/1807 | 1.000 |
| H4-F | urand | 152 | 876/876 | 1459/1481 | 635/876 | 1602/1366 | 0.793 |
| H4-F | zero | 152 | 723/723 | 1810/1916 | 576/723 | 1766/1862 | 0.826 |

## X = P

| arm | vs | urand ms | zero ms | urand gain | zero gain | cap-attributable | cap part per GPU (median) | claim | urand J | zero J |
|---|---|---|---|---|---|---|---|---|---|---|
| Ap-P | - | 877.0 [876.4, 892.8] | 717.3 [715.8, 721.5] | - | - | - | - | - | 585 | 465 |
| S152-P | Ap-P | 853.9 [852.4, 866.5] | 688.5 [687.5, 690.3] | +2.7 [+2.6, +3.2] % | +4.2 [+4.0, +4.8] % | -1.4 [-2.0, -1.3] % | -1.4 / -1.4 % | yes | 639 | 505 |
| S200-P | Ap-P | 857.7 [856.1, 873.7] | 695.4 [693.9, 698.2] | +2.3 [+2.1, +2.4] % | +3.2 [+2.8, +3.8] % | -0.9 [-1.4, -0.6] % | -0.9 / -1.1 % | no | 620 | 498 |
| S248-P | Ap-P | 868.7 [867.1, 884.0] | 711.0 [709.8, 715.5] | +1.0 [+0.9, +1.1] % | +0.9 [+0.5, +1.4] % | +0.1 [-0.5, +0.6] % | +0.1 / +0.1 % | no | 601 | 482 |
| H4-P | Ap-P | 853.3 [852.4, 864.9] | 693.1 [692.2, 696.0] | +2.8 [+2.7, +3.3] % | +3.5 [+3.3, +4.1] % | -0.7 [-1.2, -0.4] % | -0.7 / -0.5 % | no | 617 | 500 |

| arm | data | g0 CUs | g0 phase ends ms | g0 clock MHz | g1 phase ends ms | g1 clock MHz | MFMA share g0 |
|---|---|---|---|---|---|---|---|
| Ap-P | urand | 304 | 583/877 | 1372/2088 | - | - | 1.000 |
| Ap-P | zero | 304 | 423/717 | 1873/2090 | - | - | 1.000 |
| S152-P | urand | 152 | 854/854 | 1667/1455 | 738/854 | 1714/1370 | 0.899 |
| S152-P | zero | 152 | 688/688 | 2026/1882 | 590/688 | 2057/1843 | 0.885 |
| S200-P | urand | 200 | 765/858 | 1576/2084 | 858/858 | 1632/2094 | 1.000 |
| S200-P | zero | 200 | 605/695 | 1984/2090 | 695/695 | 1998/2094 | 1.000 |
| S248-P | urand | 248 | 666/869 | 1471/2087 | 869/869 | 1615/2095 | 1.000 |
| S248-P | zero | 248 | 507/711 | 1908/2090 | 711/711 | 1962/2093 | 1.000 |
| H4-P | urand | 152 | 853/853 | 1474/1471 | 600/853 | 2054/1365 | 0.783 |
| H4-P | zero | 152 | 693/693 | 1997/1886 | 585/693 | 2093/1844 | 0.873 |

## X = C

| arm | vs | urand ms | zero ms | urand gain | zero gain | cap-attributable | cap part per GPU (median) | claim | urand J | zero J |
|---|---|---|---|---|---|---|---|---|---|---|
| Ap-C | - | 881.5 [874.4, 898.2] | 721.0 [715.2, 725.4] | - | - | - | - | - | 660 | 539 |
| S152-C | Ap-C | 802.4 [797.0, 820.0] | 641.7 [635.2, 648.1] | +9.7 [+9.2, +10.0] % | +12.0 [+11.1, +12.8] % | -2.2 [-2.9, -1.2] % | -2.3 / -2.2 % | yes | 601 | 479 |
| S200-C | Ap-C | 783.1 [778.9, 797.9] | 619.6 [609.7, 626.3] | +12.5 [+12.0, +12.8] % | +16.4 [+15.7, +17.3] % | -3.4 [-4.4, -2.8] % | -3.7 / -3.0 % | yes | 586 | 463 |
| S248-C | Ap-C | 760.8 [759.2, 795.3] | 598.3 [596.8, 610.4] | +15.2 [+12.8, +16.1] % | +19.9 [+18.8, +20.8] % | -3.9 [-5.2, -3.3] % | -3.8 / -5.1 % | yes | 569 | 447 |
| H4-C | Ap-C | 824.8 [819.5, 848.5] | 670.0 [665.2, 685.1] | +6.5 [+5.8, +7.0] % | +7.2 [+5.8, +7.7] % | -0.6 [-1.0, -0.1] % | -0.7 / -0.1 % | no | 618 | 501 |

| arm | data | g0 CUs | g0 phase ends ms | g0 clock MHz | g1 phase ends ms | g1 clock MHz | MFMA share g0 |
|---|---|---|---|---|---|---|---|
| Ap-C | urand | 304 | 583/881 | 1371/1283 | - | - | 1.000 |
| Ap-C | zero | 304 | 423/721 | 1872/1316 | - | - | 1.000 |
| S152-C | urand | 152 | 802/802 | 1204/1451 | 350/802 | 1003/1365 | 0.611 |
| S152-C | zero | 152 | 642/642 | 1548/1895 | 327/642 | 1249/1842 | 0.628 |
| S200-C | urand | 200 | 783/783 | 1179/1440 | 389/783 | 994/1365 | 0.768 |
| S200-C | zero | 200 | 620/620 | 1514/1891 | 346/620 | 1246/1841 | 0.781 |
| S248-C | urand | 248 | 761/761 | 1205/1478 | 580/761 | 1152/1369 | 0.940 |
| S248-C | zero | 248 | 598/598 | 1552/1921 | 503/598 | 1488/1861 | 0.957 |
| H4-C | urand | 152 | 825/825 | 1269/1466 | 427/825 | 1252/1366 | 0.656 |
| H4-C | zero | 152 | 670/670 | 1550/1890 | 379/670 | 1328/1838 | 0.656 |

## X = Y

| arm | vs | urand ms | zero ms | urand gain | zero gain | cap-attributable | cap part per GPU (median) | claim | urand J | zero J |
|---|---|---|---|---|---|---|---|---|---|---|
| Ap-Y | - | 885.2 [880.3, 904.1] | 724.8 [719.8, 732.6] | - | - | - | - | - | 664 | 543 |
| S152-Y | Ap-Y | 806.1 [800.3, 826.3] | 650.5 [647.4, 664.6] | +9.8 [+9.3, +10.2] % | +11.4 [+10.2, +11.5] % | -1.4 [-1.6, -0.6] % | -1.4 / -1.3 % | yes | 603 | 486 |
| S200-Y | Ap-Y | 786.3 [784.5, 815.4] | 637.1 [634.5, 652.1] | +12.3 [+10.7, +12.8] % | +13.3 [+12.2, +14.1] % | -1.1 [-1.4, -0.5] % | -1.0 / -1.4 % | yes | 589 | 476 |
| S248-Y | Ap-Y | 785.6 [783.7, 823.6] | 618.7 [616.5, 632.5] | +12.4 [+9.7, +12.9] % | +17.0 [+15.7, +17.4] % | -3.9 [-5.4, -3.7] % | -3.8 / -5.1 % | yes | 588 | 462 |
| H4-Y | Ap-Y | 847.7 [845.9, 871.1] | 692.4 [687.5, 703.3] | +4.2 [+3.6, +4.6] % | +4.7 [+4.0, +5.4] % | -0.2 [-1.0, -0.1] % | -0.2 / -0.5 % | no | 635 | 517 |

| arm | data | g0 CUs | g0 phase ends ms | g0 clock MHz | g1 phase ends ms | g1 clock MHz | MFMA share g0 |
|---|---|---|---|---|---|---|---|
| Ap-Y | urand | 304 | 583/885 | 1371/1251 | - | - | 1.000 |
| Ap-Y | zero | 304 | 423/725 | 1873/1252 | - | - | 1.000 |
| S152-Y | urand | 152 | 806/806 | 1200/1449 | 352/806 | 990/1366 | 0.609 |
| S152-Y | zero | 152 | 651/651 | 1458/1913 | 311/651 | 1032/1861 | 0.601 |
| S200-Y | urand | 200 | 786/786 | 1169/1467 | 385/786 | 968/1367 | 0.763 |
| S200-Y | zero | 200 | 637/637 | 1440/1908 | 342/637 | 1073/1862 | 0.762 |
| S248-Y | urand | 248 | 786/786 | 1172/1461 | 611/786 | 1116/1369 | 0.944 |
| S248-Y | zero | 248 | 619/619 | 1490/1913 | 501/619 | 1402/1860 | 0.949 |
| H4-Y | urand | 152 | 848/848 | 1215/1470 | 436/848 | 1125/1366 | 0.647 |
| H4-Y | zero | 152 | 692/692 | 1492/1894 | 395/692 | 1216/1838 | 0.654 |

## X = Z

| arm | vs | urand ms | zero ms | urand gain | zero gain | cap-attributable | cap part per GPU (median) | claim | urand J | zero J |
|---|---|---|---|---|---|---|---|---|---|---|
| Ap-Z | - | 872.9 [872.2, 888.5] | 712.8 [712.1, 717.2] | - | - | - | - | - | 653 | 533 |
| S152-Z | Ap-Z | 787.7 [787.0, 805.4] | 631.9 [631.0, 639.0] | +10.8 [+10.3, +10.9] % | +12.8 [+12.1, +13.4] % | -1.7 [-2.2, -1.6] % | -1.8 / -1.7 % | yes | 590 | 472 |
| S200-Z | Ap-Z | 783.2 [782.1, 802.3] | 627.6 [626.5, 634.3] | +11.4 [+10.7, +11.6] % | +13.6 [+13.0, +14.3] % | -1.9 [-2.5, -1.7] % | -1.9 / -2.4 % | yes | 587 | 469 |
| S248-Z | Ap-Z | 822.9 [821.6, 840.2] | 665.4 [664.4, 671.3] | +6.1 [+5.7, +6.2] % | +7.1 [+6.7, +7.7] % | -1.0 [-1.5, -0.9] % | -1.0 / -1.0 % | no | 616 | 497 |
| H4-Z | Ap-Z | 790.0 [785.7, 807.8] | 633.5 [628.8, 644.0] | +10.5 [+9.9, +11.1] % | +12.6 [+11.3, +13.2] % | -1.8 [-2.3, -1.1] % | -1.8 / -1.2 % | yes | 591 | 473 |

| arm | data | g0 CUs | g0 phase ends ms | g0 clock MHz | g1 phase ends ms | g1 clock MHz | MFMA share g0 |
|---|---|---|---|---|---|---|---|
| Ap-Z | urand | 304 | 583/873 | 1371/1821 | - | - | 1.000 |
| Ap-Z | zero | 304 | 423/713 | 1873/1827 | - | - | 1.000 |
| S152-Z | urand | 152 | 788/788 | 1434/1462 | 452/788 | 1481/1368 | 0.710 |
| S152-Z | zero | 152 | 632/632 | 1778/1908 | 386/632 | 1723/1864 | 0.709 |
| S200-Z | urand | 200 | 783/783 | 1423/1467 | 649/783 | 1434/1369 | 0.921 |
| S200-Z | zero | 200 | 628/628 | 1773/1914 | 532/628 | 1756/1864 | 0.923 |
| S248-Z | urand | 248 | 697/823 | 1404/1819 | 823/823 | 1468/1894 | 1.000 |
| S248-Z | zero | 248 | 539/665 | 1803/1827 | 665/665 | 1808/1896 | 1.000 |
| H4-Z | urand | 152 | 790/790 | 1433/1469 | 450/790 | 1518/1366 | 0.707 |
| H4-Z | zero | 152 | 634/634 | 1794/1909 | 396/634 | 1695/1863 | 0.717 |

## X = X

| arm | vs | urand ms | zero ms | urand gain | zero gain | cap-attributable | cap part per GPU (median) | claim | urand J | zero J |
|---|---|---|---|---|---|---|---|---|---|---|
| Ap-X | - | 882.9 [881.4, 897.3] | 723.7 [721.5, 727.6] | - | - | - | - | - | 660 | 541 |
| S152-X | Ap-X | 744.4 [743.2, 766.2] | 596.8 [595.2, 602.6] | +18.5 [+17.1, +18.9] % | +21.2 [+20.4, +21.8] % | -2.2 [-2.9, -1.7] % | -2.2 / -2.8 % | yes | 557 | 446 |
| S200-X | Ap-X | 740.2 [738.8, 746.9] | 571.3 [570.7, 580.8] | +19.3 [+19.0, +20.2] % | +26.4 [+24.9, +27.2] % | -5.7 [-6.1, -3.8] % | -5.7 / -3.9 % | yes | 554 | 427 |
| S248-X | Ap-X | 712.1 [710.8, 734.5] | 572.6 [570.8, 583.6] | +23.8 [+20.7, +24.2] % | +26.2 [+24.4, +27.2] % | -1.8 [-4.9, -1.7] % | -1.8 / -1.8 % | yes | 534 | 428 |
| H4-X | Ap-X | 851.7 [850.8, 864.6] | 682.2 [681.1, 707.1] | +3.7 [+3.4, +3.9] % | +5.9 [+2.7, +6.8] % | -2.1 [-2.7, +1.1] % | -2.2 / +1.0 % | no | 638 | 510 |

| arm | data | g0 CUs | g0 phase ends ms | g0 clock MHz | g1 phase ends ms | g1 clock MHz | MFMA share g0 |
|---|---|---|---|---|---|---|---|
| Ap-X | urand | 304 | 583/883 | 1371/1945 | - | - | 1.000 |
| Ap-X | zero | 304 | 423/724 | 1873/1952 | - | - | 1.000 |
| S152-X | urand | 152 | 744/744 | 1290/1448 | 286/744 | 1171/1365 | 0.606 |
| S152-X | zero | 152 | 597/597 | 1692/1879 | 285/597 | 1528/1840 | 0.638 |
| S200-X | urand | 200 | 740/740 | 1264/1451 | 359/740 | 1156/1364 | 0.776 |
| S200-X | zero | 200 | 571/571 | 1651/1888 | 301/571 | 1478/1840 | 0.783 |
| S248-X | urand | 248 | 712/712 | 1326/1459 | 609/712 | 1319/1369 | 0.967 |
| S248-X | zero | 248 | 573/573 | 1637/1887 | 492/573 | 1604/1835 | 0.965 |
| H4-X | urand | 152 | 852/852 | 1467/1477 | 591/852 | 1700/1366 | 0.777 |
| H4-X | zero | 152 | 682/682 | 1806/1891 | 493/682 | 1818/1839 | 0.779 |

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

