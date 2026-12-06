# CU split with a light co-runner on MI300X (set amd_qk, job 589175; calibration amd_qs, job 585105)

Question: MFMA work and light work X are fixed. Is it faster to run them at the same time on split CUs than one after the other, and is any of the gain from the power cap?
X: F (FMA chain), P (pointer chase), C (HBM copy), Y (GEMV, 8 GB W in HBM), Z (GEMV, 2 MB W in L2), X (GEMV, 64 MB W in the Infinity Cache).
Arms (shared pools of ~600 ms of MFMA and ~300 ms of X on 304 rested CUs; both groups drain both pools, so the split balances itself):
- Ap-X: all 304 CUs run MFMA, then X (the reference).
- S<n>-X: n CUs (spread evenly over the 8 XCDs) start on MFMA, the other 304 - n start on X; when a pool is empty, its group moves to the other pool.
- H4-X: the same with whole XCDs: XCDs 0-3 start on MFMA, XCDs 4-7 on X (new on MI300X).

Gain = time of Ap-X / time of the arm - 1 (positive = faster). Cap-attributable part = (1 + urand gain) / (1 + zero gain) - 1, as on B200.
Script: `cd analysis && LM_DATA=../data JOB_AMD_QK=589175 python ../amd/analysis/schedule_amd.py qk` (calibration: `JOB_AMD_QS=585105 python ../amd/analysis/schedule_smoke_amd.py`).
B200 counterpart: `results/schedule_light_corunner.md` (qk: F, P, C), `results/schedule_gemv.md` (qgk: Y, Z), `results/schedule_shared_pools.md` (qt: C).
Hardware: one MI300X (gfx942, 304 CUs in 8 XCDs of 38, 750 W cap), host k002-004-v4 of the `mi3001x` partition (calibration: k002-004-v7), ROCm 7.2.0 (amdgpu driver 6.16.13).
Kernel: `amd/kernel/schedule.hip` (port of `kernel/schedule.cu`), configs: `amd/harness/configs_amd.py`. hr=none, 5 rounds, urand/zero pairs. 300 rows, all with reset_ok, no placement errors, all pools empty at the end.
**Single GPU.** Each cell is median [min, max] over the 5 rounds of one GPU. The B200 claim rule (the same sign on all boards and more than 1 %) needs more GPUs; jobs with ranks 1-3 are queued.

**Zero data is not a clean no-cap control on MI300X.** At 304 CUs, MFMA with zero data runs at ~1874 MHz, not at the ~2090 MHz of an uncapped GPU (see `thresholds_by_cu_count.md`: zero data caps from ~200-224 CUs).
So the zero arms also gain when the MFMA runs on fewer CUs, and the cap-attributable part below is a lower bound on the cap effect, not the cap effect itself.

## Findings

1. **A CU split with a memory-bound co-runner is much faster than the sequence.** Best arm with random data:
   X (Infinity Cache GEMV) S248 +23.8 %, C (copy) S248 +16.0 %, Y (HBM GEMV) S248 +12.7 % (S200 +12.6 %), Z (L2 GEMV) S200 +11.6 %.
   Energy falls with time (S248-X 533 J, Ap-X 659 J): the board stays at the cap in all arms, so energy is about time x 750 W.
2. **This gain is overlap, not a higher clock.** The zero gain is larger than the urand gain in every split arm of C, Y, Z and X, so the cap-attributable part is negative (-0.2 to -5.7 %).
   - The MFMA clock in the split is lower, not higher: ~1170-1210 MHz next to C or Y, against 1373 MHz for MFMA alone on 304 CUs. The memory co-runner takes part of the 750 W.
   - The memory side runs at the GPU's slow memory-bound clock (Y alone: ~1250 MHz), so MFMA work and memory streaming fill each other's idle units.
   - B200 agrees for C and Y (overlap, negative cap part). B200 differs for Z: there, S96-Z has a cap part of +5.9 %; here, Z behaves like Y.
3. **No gain with compute co-runners (F, P).** On B200, S112-F and S112-P gave +6 % with a cap part of +6.6 % / +7.4 %.
   - F: all arms within -0.1 to +0.5 % (urand); cap-attributable part +0.1 to +0.9 %, below the 1 % claim limit.
     The F chain is not low-power on MI300X: with F on the other 152 CUs, the MFMA clock on 152 CUs is ~1490 MHz, against 1787 MHz for 152 CUs with the rest idle.
   - P: +1.0 to +2.8 % (urand), +1.0 to +4.3 % (zero); cap-attributable part -1.4 to +0.1 %. With P on the other CUs the MFMA clock on 152 CUs is 1677 MHz.
   - In S200-F, S248-F and S200/S248-P, the X group did not finish its pool before the MFMA pool was empty (MFMA share of group 0 = 1.000), so those arms only shrink the MFMA phase to n CUs.
4. **A split by whole XCDs is worse than an even split.** H4-X (152 CUs on XCDs 0-3) against S152-X (152 CUs, 19 per XCD), urand:
   X +3.6 % against +18.6 %, Y +4.5 % against +9.8 %, C +6.9 % against +10.0 %; Z +10.4 % against +10.9 %, P and F the same.
   This matches `thresholds_by_cu_count.md`: MFMA on 4 XCDs runs slower than on all 8. Whether the memory co-runner on 4 XCDs also loses bandwidth was not measured.
5. **The best n depends on the co-runner.** n = 248 for C and X, 200-248 for Y, 152-200 for Z. The rate-vs-CU table below shows why Y needs few CUs: 152 CUs already stream HBM at the 304-CU rate.


## X = F

| arm | vs | urand ms | zero ms | urand gain | zero gain | cap-attributable | urand J | zero J |
|---|---|---|---|---|---|---|---|---|
| Ap-F | - | 879.6 [879.1, 880.2] | 719.4 [719.2, 723.8] | - | - | - | 659 | 538 |
| S152-F | Ap-F | 876.9 [876.7, 877.3] | 721.3 [721.0, 721.9] | +0.3 [+0.2, +0.4] % | -0.2 [-0.3, +0.3] % | +0.5 [+0.1, +0.6] % | 656 | 539 |
| S200-F | Ap-F | 880.3 [879.6, 880.6] | 723.2 [721.9, 723.5] | -0.0 [-0.1, +0.0] % | -0.4 [-0.5, +0.0] % | +0.4 [-0.1, +0.5] % | 658 | 541 |
| S248-F | Ap-F | 880.2 [879.5, 880.3] | 720.9 [720.7, 721.2] | -0.1 [-0.1, -0.0] % | -0.2 [-0.2, +0.4] % | +0.1 [-0.4, +0.2] % | 658 | 538 |
| H4-F | Ap-F | 875.1 [874.7, 876.1] | 722.5 [722.2, 723.6] | +0.5 [+0.5, +0.5] % | -0.4 [-0.5, +0.0] % | +0.9 [+0.4, +1.0] % | 656 | 541 |

| arm | data | g0 CUs | g0 phase ends ms | g0 clock MHz | g1 phase ends ms | g1 clock MHz | MFMA share g0 |
|---|---|---|---|---|---|---|---|
| Ap-F | urand | 304 | 582/880 | 1373/1708 | - | - | 1.000 |
| Ap-F | zero | 304 | 423/719 | 1874/1712 | - | - | 1.000 |
| S152-F | urand | 152 | 877/877 | 1488/1473 | 667/877 | 1525/1370 | 0.819 |
| S152-F | zero | 152 | 721/721 | 1798/1923 | 569/721 | 1780/1864 | 0.820 |
| S200-F | urand | 200 | 824/880 | 1474/1667 | 880/880 | 1487/1812 | 1.000 |
| S200-F | zero | 200 | 666/723 | 1808/1658 | 723/723 | 1797/1813 | 1.000 |
| S248-F | urand | 248 | 688/880 | 1426/1704 | 880/880 | 1486/1804 | 1.000 |
| S248-F | zero | 248 | 529/721 | 1837/1709 | 721/721 | 1803/1815 | 1.000 |
| H4-F | urand | 152 | 875/875 | 1459/1483 | 634/875 | 1605/1368 | 0.794 |
| H4-F | zero | 152 | 723/723 | 1811/1914 | 576/723 | 1768/1863 | 0.827 |

## X = P

| arm | vs | urand ms | zero ms | urand gain | zero gain | cap-attributable | urand J | zero J |
|---|---|---|---|---|---|---|---|---|
| Ap-P | - | 876.5 [876.4, 877.0] | 717.1 [716.7, 720.7] | - | - | - | 585 | 464 |
| S152-P | Ap-P | 852.6 [852.4, 853.2] | 687.7 [687.5, 688.2] | +2.8 [+2.7, +2.9] % | +4.3 [+4.2, +4.8] % | -1.4 [-2.0, -1.3] % | 639 | 505 |
| S200-P | Ap-P | 856.3 [856.1, 857.0] | 694.5 [693.9, 695.0] | +2.4 [+2.3, +2.4] % | +3.2 [+3.2, +3.8] % | -0.9 [-1.4, -0.7] % | 619 | 497 |
| S248-P | Ap-P | 867.9 [867.1, 868.9] | 710.3 [709.8, 713.4] | +1.0 [+0.9, +1.1] % | +1.0 [+0.5, +1.4] % | +0.1 [-0.5, +0.6] % | 601 | 482 |
| H4-P | Ap-P | 852.5 [852.4, 853.1] | 692.4 [692.2, 693.2] | +2.8 [+2.8, +2.8] % | +3.5 [+3.4, +4.1] % | -0.7 [-1.2, -0.6] % | 616 | 499 |

| arm | data | g0 CUs | g0 phase ends ms | g0 clock MHz | g1 phase ends ms | g1 clock MHz | MFMA share g0 |
|---|---|---|---|---|---|---|---|
| Ap-P | urand | 304 | 582/877 | 1374/2088 | - | - | 1.000 |
| Ap-P | zero | 304 | 423/717 | 1874/2090 | - | - | 1.000 |
| S152-P | urand | 152 | 853/853 | 1677/1460 | 736/853 | 1725/1373 | 0.899 |
| S152-P | zero | 152 | 688/688 | 2028/1888 | 589/688 | 2059/1846 | 0.884 |
| S200-P | urand | 200 | 764/856 | 1588/2084 | 856/856 | 1641/2096 | 1.000 |
| S200-P | zero | 200 | 604/695 | 1987/2090 | 695/695 | 2001/2098 | 1.000 |
| S248-P | urand | 248 | 665/868 | 1478/2087 | 868/868 | 1620/2096 | 1.000 |
| S248-P | zero | 248 | 507/710 | 1913/2090 | 710/710 | 1964/2092 | 1.000 |
| H4-P | urand | 152 | 852/852 | 1474/1470 | 600/852 | 2054/1368 | 0.784 |
| H4-P | zero | 152 | 692/692 | 1997/1902 | 585/692 | 2093/1847 | 0.874 |

## X = C

| arm | vs | urand ms | zero ms | urand gain | zero gain | cap-attributable | urand J | zero J |
|---|---|---|---|---|---|---|---|---|
| Ap-C | - | 881.7 [881.5, 882.1] | 722.0 [721.8, 722.1] | - | - | - | 661 | 541 |
| S152-C | Ap-C | 801.6 [801.2, 803.8] | 641.1 [640.5, 645.5] | +10.0 [+9.7, +10.0] % | +12.6 [+11.9, +12.7] % | -2.3 [-2.4, -1.8] % | 600 | 479 |
| S200-C | Ap-C | 782.6 [782.0, 783.3] | 619.6 [616.9, 620.3] | +12.7 [+12.5, +12.8] % | +16.5 [+16.4, +17.0] % | -3.4 [-3.8, -3.1] % | 586 | 463 |
| S248-C | Ap-C | 760.4 [759.2, 761.0] | 598.0 [597.6, 599.6] | +16.0 [+15.8, +16.1] % | +20.7 [+20.4, +20.8] % | -3.8 [-4.0, -3.7] % | 569 | 447 |
| H4-C | Ap-C | 825.0 [824.1, 826.2] | 670.9 [670.1, 672.1] | +6.9 [+6.7, +7.0] % | +7.6 [+7.4, +7.7] % | -0.7 [-0.8, -0.5] % | 618 | 502 |

| arm | data | g0 CUs | g0 phase ends ms | g0 clock MHz | g1 phase ends ms | g1 clock MHz | MFMA share g0 |
|---|---|---|---|---|---|---|---|
| Ap-C | urand | 304 | 582/882 | 1374/1359 | - | - | 1.000 |
| Ap-C | zero | 304 | 423/722 | 1874/1401 | - | - | 1.000 |
| S152-C | urand | 152 | 802/802 | 1204/1451 | 349/802 | 997/1365 | 0.610 |
| S152-C | zero | 152 | 641/641 | 1547/1904 | 327/641 | 1240/1862 | 0.628 |
| S200-C | urand | 200 | 783/783 | 1181/1465 | 388/783 | 994/1367 | 0.767 |
| S200-C | zero | 200 | 620/620 | 1515/1900 | 346/620 | 1246/1841 | 0.781 |
| S248-C | urand | 248 | 760/760 | 1214/1489 | 584/760 | 1166/1370 | 0.944 |
| S248-C | zero | 248 | 598/598 | 1560/1937 | 511/598 | 1508/1862 | 0.962 |
| H4-C | urand | 152 | 825/825 | 1279/1466 | 431/825 | 1283/1367 | 0.662 |
| H4-C | zero | 152 | 671/671 | 1568/1899 | 384/671 | 1380/1842 | 0.666 |

## X = Y

| arm | vs | urand ms | zero ms | urand gain | zero gain | cap-attributable | urand J | zero J |
|---|---|---|---|---|---|---|---|---|
| Ap-Y | - | 884.1 [883.7, 885.9] | 724.1 [723.6, 724.6] | - | - | - | 662 | 543 |
| S152-Y | Ap-Y | 805.4 [804.7, 806.4] | 649.9 [649.7, 651.2] | +9.8 [+9.7, +9.9] % | +11.4 [+11.3, +11.4] % | -1.4 [-1.6, -1.3] % | 603 | 486 |
| S200-Y | Ap-Y | 785.1 [784.5, 786.3] | 635.6 [634.5, 635.8] | +12.6 [+12.4, +12.8] % | +14.0 [+13.8, +14.1] % | -1.2 [-1.4, -1.0] % | 588 | 475 |
| S248-Y | Ap-Y | 783.9 [783.7, 786.7] | 617.4 [616.5, 618.3] | +12.7 [+12.5, +12.8] % | +17.2 [+17.1, +17.4] % | -3.9 [-4.0, -3.7] % | 587 | 462 |
| H4-Y | Ap-Y | 846.3 [845.9, 846.7] | 691.2 [687.5, 691.9] | +4.5 [+4.4, +4.6] % | +4.7 [+4.6, +5.4] % | -0.2 [-0.9, -0.1] % | 633 | 516 |

| arm | data | g0 CUs | g0 phase ends ms | g0 clock MHz | g1 phase ends ms | g1 clock MHz | MFMA share g0 |
|---|---|---|---|---|---|---|---|
| Ap-Y | urand | 304 | 582/884 | 1373/1252 | - | - | 1.000 |
| Ap-Y | zero | 304 | 423/724 | 1874/1249 | - | - | 1.000 |
| S152-Y | urand | 152 | 805/805 | 1201/1459 | 351/805 | 986/1367 | 0.609 |
| S152-Y | zero | 152 | 650/650 | 1456/1914 | 311/650 | 1009/1863 | 0.599 |
| S200-Y | urand | 200 | 785/785 | 1174/1471 | 384/785 | 977/1367 | 0.764 |
| S200-Y | zero | 200 | 636/636 | 1443/1921 | 341/636 | 1076/1863 | 0.762 |
| S248-Y | urand | 248 | 784/784 | 1176/1477 | 609/784 | 1121/1370 | 0.944 |
| S248-Y | zero | 248 | 617/617 | 1493/1907 | 500/617 | 1404/1862 | 0.949 |
| H4-Y | urand | 152 | 846/846 | 1216/1471 | 436/846 | 1130/1366 | 0.648 |
| H4-Y | zero | 152 | 691/691 | 1492/1894 | 394/691 | 1213/1839 | 0.654 |

## X = Z

| arm | vs | urand ms | zero ms | urand gain | zero gain | cap-attributable | urand J | zero J |
|---|---|---|---|---|---|---|---|---|
| Ap-Z | - | 872.7 [872.2, 873.2] | 712.5 [712.3, 716.8] | - | - | - | 652 | 533 |
| S152-Z | Ap-Z | 787.2 [787.0, 787.5] | 631.5 [631.0, 632.1] | +10.9 [+10.7, +10.9] % | +12.8 [+12.7, +13.4] % | -1.8 [-2.2, -1.7] % | 589 | 472 |
| S200-Z | Ap-Z | 782.5 [782.1, 783.0] | 627.0 [626.9, 627.2] | +11.6 [+11.4, +11.6] % | +13.6 [+13.6, +14.3] % | -1.9 [-2.4, -1.8] % | 585 | 469 |
| S248-Z | Ap-Z | 822.7 [822.1, 823.0] | 664.7 [664.5, 665.5] | +6.1 [+6.0, +6.2] % | +7.2 [+7.1, +7.7] % | -1.0 [-1.5, -1.0] % | 616 | 497 |
| H4-Z | Ap-Z | 790.6 [790.6, 791.0] | 634.7 [634.3, 636.3] | +10.4 [+10.3, +10.4] % | +12.3 [+12.0, +12.9] % | -1.7 [-2.3, -1.4] % | 592 | 475 |

| arm | data | g0 CUs | g0 phase ends ms | g0 clock MHz | g1 phase ends ms | g1 clock MHz | MFMA share g0 |
|---|---|---|---|---|---|---|---|
| Ap-Z | urand | 304 | 582/873 | 1373/1823 | - | - | 1.000 |
| Ap-Z | zero | 304 | 423/712 | 1875/1828 | - | - | 1.000 |
| S152-Z | urand | 152 | 787/787 | 1439/1473 | 451/787 | 1488/1370 | 0.710 |
| S152-Z | zero | 152 | 632/632 | 1781/1909 | 386/632 | 1726/1865 | 0.710 |
| S200-Z | urand | 200 | 782/782 | 1429/1480 | 649/782 | 1440/1371 | 0.921 |
| S200-Z | zero | 200 | 627/627 | 1773/1931 | 531/627 | 1756/1866 | 0.923 |
| S248-Z | urand | 248 | 697/823 | 1410/1823 | 823/823 | 1475/1885 | 1.000 |
| S248-Z | zero | 248 | 538/665 | 1804/1831 | 665/665 | 1811/1906 | 1.000 |
| H4-Z | urand | 152 | 791/791 | 1436/1487 | 452/791 | 1527/1368 | 0.710 |
| H4-Z | zero | 152 | 635/635 | 1798/1905 | 398/635 | 1705/1866 | 0.721 |

## X = X

| arm | vs | urand ms | zero ms | urand gain | zero gain | cap-attributable | urand J | zero J |
|---|---|---|---|---|---|---|---|---|
| Ap-X | - | 881.7 [881.4, 882.2] | 721.9 [721.5, 722.0] | - | - | - | 659 | 539 |
| S152-X | Ap-X | 743.5 [743.2, 744.5] | 595.3 [595.2, 596.2] | +18.6 [+18.5, +18.7] % | +21.2 [+21.1, +21.3] % | -2.2 [-2.2, -2.1] % | 557 | 445 |
| S200-X | Ap-X | 739.5 [738.8, 740.2] | 571.2 [570.7, 571.4] | +19.3 [+19.2, +19.3] % | +26.4 [+26.3, +26.5] % | -5.7 [-5.7, -5.5] % | 553 | 426 |
| S248-X | Ap-X | 712.0 [710.8, 729.1] | 571.7 [571.7, 572.8] | +23.8 [+21.0, +24.0] % | +26.2 [+26.0, +26.3] % | -1.8 [-4.2, -1.7] % | 533 | 427 |
| H4-X | Ap-X | 851.1 [850.8, 851.5] | 681.7 [681.1, 682.1] | +3.6 [+3.5, +3.7] % | +5.9 [+5.8, +6.0] % | -2.2 [-2.2, -2.1] % | 637 | 510 |

| arm | data | g0 CUs | g0 phase ends ms | g0 clock MHz | g1 phase ends ms | g1 clock MHz | MFMA share g0 |
|---|---|---|---|---|---|---|---|
| Ap-X | urand | 304 | 582/882 | 1372/1945 | - | - | 1.000 |
| Ap-X | zero | 304 | 423/722 | 1874/1953 | - | - | 1.000 |
| S152-X | urand | 152 | 743/743 | 1291/1456 | 285/743 | 1174/1366 | 0.606 |
| S152-X | zero | 152 | 595/595 | 1693/1888 | 285/595 | 1530/1843 | 0.638 |
| S200-X | urand | 200 | 739/739 | 1265/1469 | 358/739 | 1158/1366 | 0.776 |
| S200-X | zero | 200 | 571/571 | 1652/1887 | 300/571 | 1478/1841 | 0.783 |
| S248-X | urand | 248 | 712/712 | 1333/1456 | 609/712 | 1326/1371 | 0.967 |
| S248-X | zero | 248 | 572/572 | 1637/1892 | 491/572 | 1604/1837 | 0.965 |
| H4-X | urand | 152 | 851/851 | 1467/1480 | 591/851 | 1704/1367 | 0.777 |
| H4-X | zero | 152 | 682/682 | 1806/1891 | 492/682 | 1817/1839 | 0.779 |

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

