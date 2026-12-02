# GEMV reuse sweep: from the HBM GEMV to the L2 GEMV (sets qrs, job 25987; qrk and qrt, job 25994)

Question: the HBM GEMV (each byte of W read once) loses clock under the cap when it runs next to MMA. The L2 GEMV (W read
from L2 again and again) gains clock. Where between the two does the change happen?
One parameter: the reuse k. W is read as windows of 32 MB, each window k times, then the next window. Thus k = 1 is a stream
like the HBM GEMV, and large k is L2-resident like the L2 GEMV.
The test is the cap-attributable part = (1 + urand gain) / (1 + zero gain) - 1. With zero data, the cap does not act.
Kernel: build/schedule, Y kinds with the row keys `rk=<k> rw=<MB>` (kernel/README.md). hr=none. 5 rounds, urand/zero pairs.
Boards: qrs on 1B only (the other GPU of the allocation was bus 43). qrk and qrt on 1B, 52, 61, 9D, C3, D1, DF. All pools empty at the end.
Claim rule (the same as schedule_shared_pools.py): the same sign on all boards and more than 1 %.
Plan: plans/gemv_reuse_sweep.md. Script: `python analysis/schedule_reuse.py` (`LM_DATA=/scratch/$USER/b200pl/data`).

## Answer

- **The cap part changes sign between k = 2 and k = 3.** With k = 4 it is +1.7 to +1.8 % and claimable. The gain itself
  (random data) is claimable from k = 8 (+3.2 to +3.4 %). It reaches the L2 GEMV value (+6.0 % at 96 MMA SMs) at k = 64.
- **k = 2 to 3 is the worst place to be.** The overlap gain is gone (zero data: +1.4 to +1.8 % at k = 2, about 0 at k = 3),
  and the cap gain is not there yet. The split is only 0.2 to 0.6 % faster.
- **This is the best case.** Our MMA never touches L2, so nothing evicts the window. A real GEMM streams its operands through L2, so a real k\* is probably higher.
- For the real-workload screen: expect a cap gain from colocation only when each byte is used about 8 times or more after
  it comes from HBM, and the reused data is 64 MB or less (below).

## Findings

1. **Rate on a rested GPU (qrs, board 1B).**
   - k = 1: 7.55 TB/s (the same as the plain HBM GEMV).
   - k = 2: 10.9 TB/s.
   - k = 4: 11.4 TB/s.
   - k = 64: 11.65 TB/s. The plain L2 GEMV gives 11.7 TB/s.
   Thus the rate is almost at the L2 rate from k = 2. But the HBM traffic is 7.55 / k TB/s, so it falls only as 1/k (5.5 TB/s at k = 2).
2. **Usable L2 for this pattern (qrs, k = 64).**
   - Windows of 8 to 64 MB: 11.6 to 11.7 TB/s.
   - 96 MB: 10.6 TB/s.
   - 128 and 192 MB: 7.5 TB/s (the HBM rate).
   Thus reuse from L2 needs a working set of about 64 MB or less.
3. **SM split as a function of k (qrk, 7 boards).** Each value below is the cap-attributable part. The random-data gain is in brackets.

   | k | MMA on 64 SMs | MMA on 96 SMs | MMA clock at 96 SMs (random data) |
   |---|---|---|---|
   | 1 | -5.6 % (gain +4.0 %) | -7.2 % (gain +3.7 %) | 1512 MHz |
   | 2 | -1.2 % (gain +0.2 %) | -1.3 % (gain +0.6 %) | 1599 MHz |
   | 3 | +0.5 % (gain +0.4 %) | +0.7 % (gain +0.6 %) | 1637 MHz |
   | 4 | +1.7 % (gain +1.6 %) | +1.8 % (gain +1.6 %) | 1657 MHz |
   | 8 | +3.6 % (gain +3.2 %) | +3.9 % (gain +3.4 %) | 1694 MHz |
   | 16 | +4.2 % (gain +3.7 %) | +5.0 % (gain +4.5 %) | 1716 MHz |
   | 64 | +4.5 % (gain +3.9 %) | +6.0 % (gain +5.5 %) | 1731 MHz |

   MMA on all 148 SMs (Ap) runs at 1562-1564 MHz for every k.
   - The MMA clock in the split goes up at each step of k. The co-runner takes less power when it moves less data from HBM.
   - The end points replicate in the same job: plain HBM GEMV S96-Y gives -7.5 %, and plain L2 GEMV S96-Z gives +6.0 %
     (qgk, job 25766: -7.8 % and +5.9 %).
   - Zero data: the split model (each group drains its pool at its rested rate, then helps the other) agrees within 0.7 points
     (k = 1: +10.4 / +11.9 % against +10.1 / +11.8 % measured; k = 4 and 16: +0.1 / +0.2 % against -0.2 to -0.6 % measured).
     Thus the zero-data gain is overlap only, and it goes away when the GEMV no longer waits on HBM (k of about 3 or more).
4. **Time-chunking as a function of k (qrt, B10: 60 MMA chunks of about 10 ms, the GEMV between).**
   - k = 1: gain +2.2 %, cap part -2.5 % (plain HBM GEMV B10-Y: -2.6 %).
   - k = 4: gain +0.0 %, cap part +1.1 %, not claimable.
   - k = 16: gain +2.7 %, cap part +4.2 % (plain L2 GEMV B10-Z: +4.9 %).
   The crossover is at about the same k as for the split.

## Limits

- **No eviction.** The MMA phase in build/schedule reads its operands from shared memory. A real GEMM between two uses of
  the window would evict part of it. This changes the real k, not the curve, so measure the real L2 hit rate when profiling.
- **One window size.** The cap curve is for 32 MB windows. The window sweep was on one board, rested, without MMA.
- **Rate model.** The R100 pool sizes come from the qrs rates of one board (k = 3 interpolated). The pools empty in all rows, so this changes only the pool length, not the comparison.
- **Energy.** The energy counter is coarse (about ±50 J for each launch).
- **First try (job 25985) not used.** Its reuse rows were capped at about 57 GB/s per SM by 64-bit divisions in the TMA producer.
  The address is now computed once per grab (pool mode) or in 32 bits (quota mode). The MMA loop SASS is the same as before (all 4 clusters).

## Predictions (reference only)

The plan said that the cap part would cross zero later than the rate does (k > 2), because HBM traffic falls only as 1/k.
It crossed between k = 2 and 3, and the rate was already at 94 % of the L2 rate at k = 2. This is about as predicted.

## Script output

rows 48, boards ['1B'] (reset_ok rows only), pools not emptied: none

## qrs (job 25987): rate vs reuse k on 148 rested SMs (window 32 MB); Yp and Zp are the end points

| row | SMs | k | rate TB/s (W used) | clock MHz | mean power W | HBM rate TB/s (rate / k) | GB/s per SM |
|---|---|---|---|---|---|---|---|
| Yp | 148 | 1 | 7.55 [7.55, 7.55] | 1965 [1965, 1965] | 368 [368, 368] | 7.55 [7.55, 7.55] | 51.0 [51.0, 51.0] |
| R1 | 148 | 1 | 7.55 [7.55, 7.55] | 1964 [1964, 1964] | 450 [450, 450] | 7.55 [7.55, 7.55] | 51.0 [51.0, 51.0] |
| R2 | 148 | 2 | 10.92 [10.92, 10.92] | 1963 [1963, 1963] | 666 [666, 666] | 5.46 [5.46, 5.46] | 73.8 [73.8, 73.8] |
| R4 | 148 | 4 | 11.44 [11.44, 11.44] | 1964 [1964, 1964] | 292 [292, 292] | 2.86 [2.86, 2.86] | 77.3 [77.3, 77.3] |
| R8 | 148 | 8 | 11.55 [11.55, 11.55] | 1964 [1964, 1964] | 640 [640, 640] | 1.44 [1.44, 1.44] | 78.1 [78.1, 78.1] |
| R16 | 148 | 16 | 11.61 [11.61, 11.61] | 1964 [1964, 1964] | 413 [413, 413] | 0.73 [0.73, 0.73] | 78.5 [78.5, 78.5] |
| R64 | 148 | 64 | 11.65 [11.65, 11.65] | 1964 [1964, 1964] | 432 [432, 432] | 0.18 [0.18, 0.18] | 78.7 [78.7, 78.7] |
| Zp | 148 | inf | 11.70 [11.70, 11.70] | 1964 [1964, 1964] | 297 [297, 297] | 0.00 [0.00, 0.00] | 79.1 [79.1, 79.1] |

## qrs: window size at k = 64 (where the window stops fitting in L2)

| row | SMs | k | rate TB/s (W used) | clock MHz | mean power W | HBM rate TB/s (rate / k) | GB/s per SM |
|---|---|---|---|---|---|---|---|
| R64w8 | 148 | 64 | 11.66 [11.66, 11.66] | 1964 [1964, 1964] | 509 [509, 509] | 0.18 [0.18, 0.18] | 78.8 [78.8, 78.8] |
| R64w16 | 148 | 64 | 11.66 [11.66, 11.66] | 1964 [1964, 1964] | 175 [175, 175] | 0.18 [0.18, 0.18] | 78.8 [78.8, 78.8] |
| R64 | 148 | 64 | 11.65 [11.65, 11.65] | 1964 [1964, 1964] | 432 [432, 432] | 0.18 [0.18, 0.18] | 78.7 [78.7, 78.7] |
| R64w64 | 148 | 64 | 11.59 [11.59, 11.59] | 1964 [1964, 1964] | 425 [425, 425] | 0.18 [0.18, 0.18] | 78.3 [78.3, 78.3] |
| R64w96 | 148 | 64 | 10.60 [10.60, 10.60] | 1964 [1964, 1964] | 674 [674, 674] | 0.17 [0.17, 0.17] | 71.6 [71.6, 71.6] |
| R64w128 | 148 | 64 | 7.52 [7.52, 7.52] | 1964 [1964, 1964] | 538 [538, 538] | 0.12 [0.12, 0.12] | 50.8 [50.8, 50.8] |
| R64w192 | 148 | 64 | 7.48 [7.48, 7.48] | 1965 [1965, 1965] | 543 [543, 543] | 0.12 [0.12, 0.12] | 50.6 [50.6, 50.6] |

## qrs: rate vs SM count (pool on n SMs, the others idle), window 32 MB

| row | SMs | k | rate TB/s (W used) | clock MHz | mean power W | HBM rate TB/s (rate / k) | GB/s per SM |
|---|---|---|---|---|---|---|---|
| R1n52 | 52 | 1 | 3.91 [3.91, 3.91] | 1963 [1963, 1963] | 508 [508, 508] | 3.91 [3.91, 3.91] | 75.2 [75.2, 75.2] |
| R1n84 | 84 | 1 | 6.00 [6.00, 6.00] | 1964 [1964, 1964] | 670 [670, 670] | 6.00 [6.00, 6.00] | 71.4 [71.4, 71.4] |
| R4n52 | 52 | 4 | 4.05 [4.05, 4.05] | 1962 [1962, 1962] | 389 [389, 389] | 1.01 [1.01, 1.01] | 77.8 [77.8, 77.8] |
| R4n84 | 84 | 4 | 6.51 [6.51, 6.51] | 1963 [1963, 1963] | 310 [310, 310] | 1.63 [1.63, 1.63] | 77.5 [77.5, 77.5] |
| R16n52 | 52 | 16 | 4.09 [4.09, 4.09] | 1962 [1962, 1962] | 329 [329, 329] | 0.26 [0.26, 0.26] | 78.7 [78.7, 78.7] |
| R16n84 | 84 | 16 | 6.61 [6.61, 6.61] | 1964 [1964, 1964] | 291 [291, 291] | 0.41 [0.41, 0.41] | 78.6 [78.6, 78.6] |

## qrs: quota mode (each CTA reads its slice of each window) against pool mode

| row | SMs | k | rate TB/s (W used) | clock MHz | mean power W | HBM rate TB/s (rate / k) | GB/s per SM |
|---|---|---|---|---|---|---|---|
| Rq4 | 148 | 4 | 11.36 [11.36, 11.36] | 1964 [1964, 1964] | 0 [0, 0] | 2.84 [2.84, 2.84] | 76.7 [76.7, 76.7] |
| R4 | 148 | 4 | 11.44 [11.44, 11.44] | 1964 [1964, 1964] | 292 [292, 292] | 2.86 [2.86, 2.86] | 77.3 [77.3, 77.3] |
| Rq16 | 148 | 16 | 11.37 [11.37, 11.37] | 1964 [1964, 1964] | 644 [644, 644] | 0.71 [0.71, 0.71] | 76.8 [76.8, 76.8] |
| R16 | 148 | 16 | 11.61 [11.61, 11.61] | 1964 [1964, 1964] | 413 [413, 413] | 0.73 [0.73, 0.73] | 78.5 [78.5, 78.5] |

## qrs: split path check, S96-R16 (MMA on 96 SMs, R16 on 52; shared pools)

| arm | data | total ms | MMA clock MHz |
|---|---|---|---|
| S96-R16 | urand | 137.8 [137.8, 137.8] | 1777 [1777, 1777] |
| S96-R16 | zero | 133.0 [133.0, 133.0] | 1845 [1845, 1845] |
rows 1750, boards ['1B', '52', '61', '9D', 'C3', 'D1', 'DF'], pools not emptied: none

## qrk (job 25994): total time, MMA clock (group 0), co-runner clock (group 1) and energy per arm

| arm | data | total ms | MMA clock MHz | GEMV clock MHz | energy J |
|---|---|---|---|---|---|
| Ap-R1 | urand | 1008.1 [999.8, 1015.0] | 1562 [1550, 1582] | 1738 [1716, 1779] | 975 [950, 981] |
| Ap-R1 | zero | 897.8 [896.5, 898.6] | 1850 [1845, 1852] | 1922 [1900, 1952] | 595 [574, 618] |
| S64-R1 | urand | 971.4 [958.1, 978.3] | 1527 [1510, 1547] | 1636 [1624, 1668] | 966 [899, 980] |
| S64-R1 | zero | 815.2 [812.9, 817.0] | 1837 [1831, 1846] | 1950 [1935, 1964] | 616 [604, 656] |
| S96-R1 | urand | 972.7 [961.1, 981.3] | 1512 [1499, 1530] | 1619 [1602, 1638] | 955 [899, 975] |
| S96-R1 | zero | 802.4 [801.0, 804.3] | 1847 [1843, 1852] | 1964 [1961, 1965] | 631 [604, 645] |
| Ap-R2 | urand | 1027.1 [1015.7, 1036.5] | 1564 [1551, 1582] | 1776 [1760, 1811] | 978 [971, 1040] |
| Ap-R2 | zero | 903.7 [900.6, 907.1] | 1850 [1845, 1852] | 1892 [1866, 1912] | 609 [569, 635] |
| S64-R2 | urand | 1024.3 [1013.8, 1034.4] | 1600 [1579, 1617] | 1756 [1737, 1775] | 999 [959, 1042] |
| S64-R2 | zero | 889.5 [886.2, 892.5] | 1847 [1843, 1852] | 1963 [1957, 1964] | 650 [623, 665] |
| S96-R2 | urand | 1020.5 [1009.0, 1033.3] | 1599 [1580, 1617] | 1719 [1700, 1739] | 988 [975, 1023] |
| S96-R2 | zero | 887.2 [885.5, 889.1] | 1847 [1842, 1852] | 1964 [1961, 1965] | 642 [626, 666] |
| Ap-R3 | urand | 1012.6 [1006.0, 1021.5] | 1564 [1551, 1582] | 1896 [1886, 1902] | 961 [931, 977] |
| Ap-R3 | zero | 894.4 [893.3, 895.5] | 1850 [1845, 1852] | 1964 [1962, 1965] | 579 [540, 608] |
| S64-R3 | urand | 1011.2 [999.4, 1017.9] | 1636 [1619, 1655] | 1823 [1814, 1849] | 982 [963, 1012] |
| S64-R3 | zero | 896.2 [892.8, 899.3] | 1847 [1843, 1852] | 1963 [1956, 1964] | 604 [593, 627] |
| S96-R3 | urand | 1007.4 [994.2, 1018.5] | 1637 [1617, 1656] | 1756 [1738, 1781] | 988 [952, 1015] |
| S96-R3 | zero | 894.8 [892.9, 896.3] | 1847 [1842, 1852] | 1964 [1961, 1965] | 601 [577, 624] |
| Ap-R4 | urand | 1016.2 [1006.7, 1023.4] | 1562 [1552, 1582] | 1909 [1892, 1911] | 955 [927, 974] |
| Ap-R4 | zero | 897.5 [896.3, 898.6] | 1850 [1845, 1852] | 1964 [1962, 1965] | 560 [527, 592] |
| S64-R4 | urand | 1000.1 [989.1, 1010.5] | 1658 [1644, 1681] | 1872 [1856, 1893] | 960 [951, 978] |
| S64-R4 | zero | 900.3 [896.8, 903.3] | 1847 [1843, 1852] | 1964 [1956, 1964] | 581 [564, 600] |
| S96-R4 | urand | 999.5 [987.3, 1011.0] | 1657 [1639, 1675] | 1778 [1759, 1800] | 983 [936, 1008] |
| S96-R4 | zero | 899.1 [897.2, 900.7] | 1847 [1843, 1852] | 1964 [1961, 1965] | 584 [560, 596] |
| Ap-R8 | urand | 1017.2 [1006.0, 1023.6] | 1564 [1549, 1582] | 1909 [1898, 1917] | 917 [900, 967] |
| Ap-R8 | zero | 897.5 [896.2, 898.8] | 1850 [1845, 1852] | 1964 [1962, 1965] | 535 [515, 554] |
| S64-R8 | urand | 983.4 [975.4, 992.9] | 1691 [1676, 1708] | 1935 [1919, 1949] | 969 [943, 984] |
| S64-R8 | zero | 901.3 [897.6, 904.0] | 1847 [1843, 1852] | 1964 [1957, 1964] | 544 [538, 559] |
| S96-R8 | urand | 981.4 [972.7, 993.9] | 1694 [1671, 1709] | 1813 [1795, 1830] | 963 [910, 975] |
| S96-R8 | zero | 901.1 [899.1, 902.7] | 1847 [1843, 1852] | 1964 [1961, 1965] | 537 [524, 551] |
| Ap-R16 | urand | 1015.9 [1006.2, 1022.7] | 1564 [1552, 1583] | 1904 [1902, 1910] | 902 [884, 914] |
| Ap-R16 | zero | 897.5 [896.1, 899.0] | 1850 [1845, 1852] | 1964 [1962, 1965] | 503 [492, 535] |
| S64-R16 | urand | 979.0 [970.8, 984.9] | 1703 [1692, 1717] | 1955 [1948, 1963] | 937 [919, 969] |
| S64-R16 | zero | 901.8 [898.0, 904.4] | 1847 [1843, 1852] | 1964 [1957, 1964] | 515 [494, 530] |
| S96-R16 | urand | 969.8 [963.0, 981.5] | 1716 [1695, 1728] | 1837 [1817, 1851] | 964 [905, 995] |
| S96-R16 | zero | 902.1 [900.1, 903.2] | 1846 [1844, 1852] | 1964 [1961, 1965] | 518 [499, 535] |
| Ap-R64 | urand | 1015.0 [1004.8, 1022.3] | 1564 [1551, 1585] | 1913 [1899, 1919] | 884 [880, 901] |
| Ap-R64 | zero | 897.5 [896.0, 898.9] | 1850 [1845, 1852] | 1964 [1962, 1965] | 505 [486, 510] |
| S64-R64 | urand | 975.8 [970.7, 982.0] | 1709 [1696, 1719] | 1964 [1960, 1965] | 940 [905, 956] |
| S64-R64 | zero | 902.0 [898.1, 904.6] | 1846 [1843, 1852] | 1964 [1957, 1964] | 502 [478, 513] |
| S96-R64 | urand | 962.1 [955.4, 975.4] | 1731 [1707, 1744] | 1853 [1830, 1864] | 954 [905, 978] |
| S96-R64 | zero | 902.4 [900.9, 904.0] | 1846 [1844, 1852] | 1964 [1961, 1965] | 505 [486, 515] |
| Ap-Y | urand | 1008.1 [998.9, 1015.3] | 1563 [1549, 1583] | 1739 [1714, 1776] | 979 [937, 998] |
| Ap-Y | zero | 897.7 [896.4, 898.4] | 1850 [1845, 1852] | 1922 [1902, 1952] | 604 [589, 614] |
| S96-Y | urand | 969.4 [958.7, 979.3] | 1510 [1496, 1526] | 1614 [1595, 1630] | 953 [900, 964] |
| S96-Y | zero | 797.2 [795.8, 799.2] | 1847 [1843, 1852] | 1964 [1961, 1965] | 622 [607, 643] |
| Ap-Z | urand | 1014.4 [1006.4, 1022.9] | 1565 [1551, 1582] | 1913 [1902, 1919] | 892 [869, 916] |
| Ap-Z | zero | 897.5 [896.1, 898.9] | 1850 [1845, 1852] | 1964 [1962, 1965] | 490 [472, 504] |
| S96-Z | urand | 957.9 [954.5, 973.6] | 1739 [1710, 1745] | 1861 [1833, 1867] | 946 [905, 977] |
| S96-Z | zero | 902.3 [900.5, 903.6] | 1846 [1844, 1852] | 1964 [1961, 1965] | 499 [469, 505] |

## qrk: gain of the split over Ap-X, T_Ap / T_S - 1 (%), and the cap-attributable part

| arm | urand % | zero % | cap-attributable % | urand gain claimable | cap part claimable | MMA clock urand MHz | GEMV GB/s per SM urand | energy Ap/S - 1 urand % | boards |
|---|---|---|---|---|---|---|---|---|---|
| S64-R1 | +4.03 [+3.56, +4.35] | +10.10 [+9.74, +10.45] | -5.62 [-5.78, -5.50] | yes | yes | 1527 [1510, 1547] | 62.8 [61.8, 63.1] | +1.1 [-0.9, +5.6] | 7 |
| S96-R1 | +3.71 [+3.24, +4.03] | +11.83 [+11.73, +11.92] | -7.24 [-7.75, -7.02] | yes | yes | 1512 [1499, 1530] | 63.2 [62.7, 64.0] | +2.2 [+0.5, +6.7] | 7 |
| S64-R2 | +0.21 [+0.06, +0.40] | +1.42 [+1.13, +2.18] | -1.19 [-1.84, -0.95] | no | no | 1600 [1579, 1617] | 68.6 [67.6, 68.9] | -2.6 [-4.2, +5.1] | 7 |
| S96-R2 | +0.61 [+0.25, +0.68] | +1.82 [+1.53, +2.16] | -1.26 [-1.78, -0.94] | no | no | 1599 [1580, 1617] | 67.4 [66.5, 68.2] | -1.6 [-4.4, +6.1] | 7 |
| S64-R3 | +0.43 [-0.05, +0.74] | -0.31 [-0.42, +0.12] | +0.46 [+0.30, +1.17] | no | no | 1636 [1619, 1655] | 71.7 [70.7, 71.9] | -1.5 [-6.0, -0.2] | 7 |
| S96-R3 | +0.63 [+0.17, +1.18] | -0.04 [-0.09, +0.05] | +0.70 [+0.12, +1.22] | no | no | 1637 [1617, 1656] | 69.0 [68.1, 70.0] | -3.4 [-5.9, +1.8] | 7 |
| S64-R4 | +1.59 [+0.92, +1.78] | -0.42 [-0.52, +0.02] | +1.72 [+1.31, +2.29] | no | yes | 1658 [1644, 1681] | 73.3 [72.3, 73.8] | -0.5 [-3.0, +1.6] | 7 |
| S96-R4 | +1.63 [+0.98, +2.17] | -0.18 [-0.23, -0.09] | +1.82 [+1.07, +2.40] | no | yes | 1657 [1639, 1675] | 69.9 [69.1, 70.8] | -2.9 [-4.0, +1.2] | 7 |
| S64-R8 | +3.17 [+2.64, +3.48] | -0.54 [-0.59, -0.05] | +3.61 [+3.17, +4.04] | yes | yes | 1691 [1676, 1708] | 76.1 [75.1, 76.7] | -5.8 [-7.1, +2.5] | 7 |
| S96-R8 | +3.43 [+2.55, +4.50] | -0.38 [-0.43, -0.31] | +3.85 [+2.88, +4.96] | yes | yes | 1694 [1671, 1709] | 71.3 [70.7, 72.1] | -4.6 [-5.5, +0.7] | 7 |
| S64-R16 | +3.66 [+3.50, +4.13] | -0.58 [-0.64, -0.10] | +4.24 [+4.10, +4.39] | yes | yes | 1703 [1692, 1717] | 77.0 [76.5, 77.8] | -3.9 [-5.7, -2.5] | 7 |
| S96-R16 | +4.54 [+3.85, +5.49] | -0.47 [-0.52, -0.40] | +4.97 [+4.32, +5.99] | yes | yes | 1716 [1695, 1728] | 72.4 [71.7, 73.0] | -6.4 [-8.2, -0.6] | 7 |
| S64-R64 | +3.87 [+3.51, +4.32] | -0.62 [-0.67, -0.13] | +4.46 [+4.21, +4.72] | yes | yes | 1709 [1696, 1719] | 77.4 [77.2, 78.3] | -5.7 [-7.8, -2.7] | 7 |
| S96-R64 | +5.53 [+4.43, +6.24] | -0.56 [-0.61, -0.44] | +6.03 [+5.00, +6.84] | yes | yes | 1731 [1707, 1744] | 73.2 [72.2, 73.6] | -6.6 [-9.4, -2.7] | 7 |
| S96-Y | +4.18 [+3.37, +4.32] | +12.61 [+12.41, +12.69] | -7.48 [-8.24, -7.42] | yes | yes | 1510 [1496, 1526] | 64.4 [63.7, 65.0] | +1.9 [-0.3, +8.7] | 7 |
| S96-Z | +5.49 [+4.90, +6.19] | -0.51 [-0.55, -0.41] | +6.02 [+5.42, +6.75] | yes | yes | 1739 [1710, 1745] | 73.9 [72.8, 74.1] | -4.3 [-11.1, -3.2] | 7 |

Energy counter is coarse (about +-50 J per launch). Y = plain Yp (the k = 1 end point), Z = plain Zp (the large-k end point).

## qrk: split model for zero data (no cap): each group drains its own pool at its rested rate, then helps the other

| arm | model: GEMV group done ms | model total ms | model gain % | measured gain % (zero) |
|---|---|---|---|---|
| S64-R1 | 372 | 813 | +10.4 | +10.1 [+9.7, +10.4] |
| S96-R1 | 571 | 803 | +11.9 | +11.8 [+11.7, +11.9] |
| S64-R4 | 520 | 897 | +0.1 | -0.4 [-0.5, +0.0] |
| S96-R4 | 836 | 896 | +0.2 | -0.2 [-0.2, -0.1] |
| S64-R16 | 520 | 897 | +0.1 | -0.6 [-0.6, -0.1] |
| S96-R16 | 839 | 897 | +0.1 | -0.5 [-0.5, -0.4] |

## qrt (job 25994): time-chunking with Rk. Total time and time per kind (sum, median SM)

| arm | data | total ms | MMA ms | GEMV ms | MMA clock | GEMV clock | energy J |
|---|---|---|---|---|---|---|---|
| A-R1 | urand | 1012.7 [1005.6, 1018.3] | 710.3 [702.6, 715.7] | 300.0 [298.9, 300.3] | 1564 [1553, 1581] | 1750 [1723, 1786] | 972 [964, 1021] |
| A-R1 | zero | 901.7 [900.3, 903.8] | 600.3 [599.7, 602.1] | 299.2 [298.2, 299.4] | 1850 [1845, 1852] | 1935 [1910, 1965] | 613 [602, 631] |
| B10-R1 | urand | 991.1 [977.0, 1001.8] | 715.5 [711.0, 729.6] | 270.4 [262.3, 276.1] | 1526 [1510, 1539] | 1588 [1569, 1621] | 992 [942, 996] |
| B10-R1 | zero | 861.2 [840.0, 863.0] | 600.7 [600.2, 603.1] | 257.1 [233.6, 260.8] | 1850 [1841, 1851] | 1873 [1852, 1933] | 602 [584, 657] |
| A-R4 | urand | 1019.3 [1012.7, 1025.2] | 710.6 [701.6, 715.9] | 301.9 [301.7, 302.4] | 1563 [1552, 1583] | 1906 [1903, 1908] | 948 [929, 961] |
| A-R4 | zero | 900.4 [898.4, 903.5] | 600.3 [599.7, 602.1] | 293.7 [293.5, 293.9] | 1850 [1845, 1852] | 1964 [1962, 1965] | 538 [526, 580] |
| B10-R4 | urand | 1018.3 [1010.0, 1028.5] | 673.3 [665.3, 681.1] | 336.3 [333.0, 340.2] | 1647 [1629, 1664] | 1688 [1673, 1699] | 999 [971, 1036] |
| B10-R4 | zero | 910.1 [907.8, 913.7] | 600.5 [599.9, 602.6] | 302.3 [301.8, 303.0] | 1850 [1842, 1852] | 1907 [1900, 1910] | 574 [558, 588] |
| A-R16 | urand | 1024.1 [1015.2, 1031.0] | 710.8 [701.4, 717.6] | 304.4 [303.4, 305.4] | 1563 [1549, 1584] | 1905 [1898, 1911] | 907 [897, 951] |
| A-R16 | zero | 904.5 [902.3, 907.6] | 600.3 [599.7, 602.2] | 295.2 [295.0, 295.6] | 1850 [1845, 1852] | 1964 [1962, 1965] | 507 [501, 552] |
| B10-R16 | urand | 993.8 [988.1, 1006.2] | 653.3 [648.1, 661.3] | 331.4 [329.0, 335.3] | 1706 [1682, 1715] | 1732 [1714, 1750] | 969 [929, 980] |
| B10-R16 | zero | 917.0 [914.5, 920.3] | 600.5 [599.9, 602.6] | 307.1 [306.7, 307.9] | 1851 [1842, 1852] | 1886 [1880, 1887] | 524 [504, 533] |

## qrt: time-chunking against A (all MMA, then all GEMV), T_A / T_B10 - 1 (%)

| arm | urand % | zero % | cap-attributable % | urand gain claimable | cap part claimable | boards |
|---|---|---|---|---|---|---|
| B10-R1 | +2.23 [+1.65, +2.93] | +4.71 [+4.33, +7.59] | -2.50 [-4.85, -1.56] | yes | yes | 7 |
| B10-R4 | +0.03 [-0.48, +0.47] | -1.06 [-1.11, -0.96] | +1.13 [+0.56, +1.60] | no | no | 7 |
| B10-R16 | +2.74 [+2.34, +3.22] | -1.34 [-1.40, -1.25] | +4.15 [+3.69, +4.67] | yes | yes | 7 |
