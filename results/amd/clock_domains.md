# Clock domains of MI300X: one CU or one whole XCD of MFMA (set amd_dom, jobs 596089, 596120, 596121; thermal counters: 596150, 596151)

Question: which CUs share a clock? B200 needs an inferred map of 8 clock domains (`results/clock_domains.md`). On MI300X the XCD of a CU is read from the hardware (`XCC_ID`), so the question is whether the XCD is the clock domain, and whether XCDs are coupled.
Method: `build/amd/burst` (`amd/kernel/burst.hip`). M phase of 1.5 s with MFMA on one CU (`mper=`, slot 0 of XCD d, zero data) or on all 38 CUs of XCD d (`mdom=d`, urand and zero), and an idle row.
The FMA ruler runs on every CU (`gap=dense`), and `cuwin=300:1450` gives the clock (`clock64` / wall) and the ruler rate of every CU over 300-1450 ms. 2 rounds per job.
Script: `cd analysis && LM_DATA=../data JOB_AMD_DOM=596089,596120,596121,596150,596151 python ../amd/analysis/clockdom_amd.py dom`.
B200 counterpart: `results/clock_domains.md` (dom2), and finding 0 of `results/cross_domain_throttle.md`.
Hardware: three MI300X (gfx942, 304 CUs in 8 XCDs of 38, 750 W cap) of the `mi3001x` partition: k002-004-v4 (job 596089), v1 (596120, 596150), v6 (596121, 596151). ROCm 7.2.0 (amdgpu driver 6.16.13).
250 rows, all with reset_ok and no placement errors. Cells are median [min, max] over the three GPUs of the per-GPU median.
Jobs 596150 and 596151 repeat the set on v1 and v6 with four more `gpu_metrics` counters (socket thermal, VR thermal, HBM thermal and PROCHOT residency; `share_*` = share of 1 ms samples in which the counter moved).
The thermal-share and hotspot columns come from those two jobs only (two GPUs).

## Findings

1. **The XCD is the clock domain.** All 38 CUs of an XCD run at one clock: with MFMA on all CUs of XCD d, every CU of XCD d is at the same MHz, and with MFMA on one CU, that CU runs at the clock of its XCD.
   The ruler FMA rate per MHz is 0.1171 on every CU and in every row, so `clock64` gives real speed. At idle the 8 XCDs are at 2060-2088 MHz (spread 18-26 MHz).
2. **MFMA on one CU changes no clock.** With zero data on one CU, no CU anywhere drops by more than 20 MHz.
   B200: zero-data MMA on one SM slows every SM of its domain by ~120 MHz (1965 to ~1845 MHz).
3. **XCDs come in pairs (0,1), (2,3), (4,5), (6,7).** The same on all three GPUs:
   - Even XCD loaded (all 38 CUs): zero data: itself -60 to -72 MHz, its odd partner -43 to -52 MHz, all other XCDs 0. urand: itself -220 to -320, partner -168 to -278, others 0.
   - Odd XCD loaded: zero data: only itself (-44 to -51 MHz), the even partner does not move (except where the thermal limit of finding 4 acts). urand: itself -243 to -340, the partner -127 to -230 (more where the thermal limit acts).
   - So the pair coupling is one-way with zero data and two-way with urand. The pairs probably are the two XCDs on one I/O die (MI300X has 4 I/O dies with 2 XCDs each); this was not checked.
4. **A socket thermal limit cuts all XCDs, and odd XCDs set it off.** With urand on one odd XCD, all other XCDs sometimes drop together, at lower board power (as low as 471 W) and with no PPT.
   In the jobs with the thermal counters, this happens exactly in the rows where the socket thermal counter moves (table below); VR, HBM thermal and PROCHOT never move.
   - v1 (64 C at rest, 74-77 C in these rows): XCD 1, 3 and 7 urand: the other XCDs -282 to -361 MHz, socket thermal share 0.44-0.46, board 489-539 W. XCD 1 zero: -6 to -35 MHz, share 0.26.
   - v6 (49 C at rest): XCD 5 and 7 urand: the other XCDs -48 to -81 MHz, share 0.15-0.22; XCD 1 and 3 urand: no chip-wide drop and share 0.
   - Even XCDs set it off only on v1 and only a little (XCD 4 and 6 urand: share 0.05-0.10, others -0 to -37 MHz).
   - The hotter the GPU, the more odd XCDs set it off. Why the odd XCDs do (a hotspot sensor near them, or hotter odd XCDs) is not known. The odd XCDs are also 7-85 MHz slower than the even XCDs in most loads (`thresholds_by_cu_count.md`).

Socket thermal limit, jobs 596150 (v1) and 596151 (v6): change of the XCDs outside the loaded pair against idle (MHz), and the counters

| GPU | load | other XCDs MHz | socket thermal share | PPT share | board W | hotspot C |
|---|---|---|---|---|---|---|
| v1 | xcd1 urand | -357 to -361 | 0.46 | 0.00 | 489 | 77 |
| v1 | xcd3 urand | -311 to -320 | 0.44 | 0.00 | 526 | 76 |
| v1 | xcd7 urand | -282 to -289 | 0.46 | 0.01 | 539 | 76 |
| v1 | xcd5 urand | -87 to -93 | 0.25 | 0.00 | 621 | 76 |
| v1 | xcd1 zero | -6 to -8 | 0.26 | 0.00 | 605 | 74 |
| v1 | xcd6 urand | -34 to -37 | 0.10 | 0.00 | 631 | 75 |
| v1 | xcd0 / xcd2 urand | -2 to +1 | 0.00 | 0.00 | 640-645 | 72-73 |
| v6 | xcd5 urand | -78 to -81 | 0.22 | 0.00 | 608 | 70 |
| v6 | xcd7 urand | -48 to -50 | 0.15 | 0.00 | 616 | 69 |
| v6 | xcd1 / xcd3 urand | +3 to +5 | 0.00 | 0.00 | 630-634 | 65-66 |
| v6 | xcd0 / xcd2 urand | -2 to +1 | 0.00 | 0.00 | 623-625 | 65-66 |

## Comparison with B200

| Question | B200 | MI300X |
|---|---|---|
| Clock domains | 8 GPC-like domains, map inferred per board | the 8 XCDs (read from the hardware), coupled in pairs |
| MMA on one SM / CU, zero data | its domain -120 MHz | no change |
| MMA on a whole domain, zero data | -117 MHz (MMA offset) | -46 to -72 MHz; an even XCD also slows its partner by 43-52 MHz |
| Limit that is not the power cap | not seen | socket thermal limit, chip-wide, set off mainly by odd XCDs; the hotter GPU sets it off more |

## Idle: clock of each XCD (median over its 38 CUs), MHz

| XCD 0 | XCD 1 | XCD 2 | XCD 3 | XCD 4 | XCD 5 | XCD 6 | XCD 7 | spread (max - min) | ruler FMA per us / MHz |
|---|---|---|---|---|---|---|---|---|---|
| 2077 [2076, 2078] | 2067 [2060, 2067] | 2081 [2065, 2086] | 2067 [2060, 2080] | 2079 [2077, 2088] | 2068 [2064, 2071] | 2075 [2072, 2083] | 2069 [2068, 2080] | 21 [18, 26] | 0.1171 [0.1171, 0.1171] |

## MFMA on one CU (slot 0 of XCD d, zero data) or on all 38 CUs of XCD d: clock of the MFMA CUs, of the other CUs of XCD d,
## and of the other 7 XCDs (lowest and highest XCD median), MHz; change against idle in ()

| arm | data | MFMA CUs | MFMA CU MHz | other CUs of XCD d | other XCDs, lowest | other XCDs, highest | CUs below idle - 20 MHz outside XCD d | board W |
|---|---|---|---|---|---|---|---|---|
| one0 | zero | 1 | 2075 [2074, 2077] | 2075 [2074, 2077] | 2061 [2058, 2066] | 2086 [2078, 2088] | 0 [0, 0] | 532 [527, 555] |
| one1 | zero | 1 | 2065 [2058, 2066] | 2065 [2058, 2066] | 2067 [2060, 2071] | 2086 [2078, 2088] | 0 [0, 0] | 533 [527, 554] |
| one2 | zero | 1 | 2080 [2063, 2084] | 2080 [2063, 2084] | 2060 [2059, 2066] | 2080 [2078, 2088] | 0 [0, 0] | 531 [527, 556] |
| one3 | zero | 1 | 2066 [2059, 2080] | 2066 [2059, 2080] | 2063 [2061, 2067] | 2088 [2079, 2088] | 0 [0, 0] | 530 [528, 555] |
| one4 | zero | 1 | 2076 [2075, 2086] | 2076 [2075, 2086] | 2061 [2061, 2066] | 2083 [2076, 2086] | 0 [0, 0] | 532 [527, 555] |
| one5 | zero | 1 | 2067 [2062, 2069] | 2067 [2062, 2069] | 2061 [2060, 2066] | 2085 [2078, 2087] | 0 [0, 0] | 531 [527, 556] |
| one6 | zero | 1 | 2074 [2070, 2082] | 2074 [2070, 2082] | 2061 [2058, 2066] | 2085 [2078, 2088] | 0 [0, 0] | 531 [527, 555] |
| one7 | zero | 1 | 2068 [2067, 2079] | 2068 [2067, 2079] | 2060 [2060, 2066] | 2086 [2078, 2088] | 0 [0, 0] | 533 [525, 557] |
| xcd0 | zero | 38 | 2010 [2008, 2013] | - | 2021 [2013, 2022] | 2085 [2078, 2088] | 38 [38, 38] | 584 [581, 609] |
| xcd0 | urand | 38 | 1836 [1835, 1853] | - | 1881 [1873, 1886] | 2085 [2079, 2088] | 38 [38, 38] | 632 [626, 653] |
| xcd1 | zero | 38 | 2011 [1928, 2021] | - | 2062 [1981, 2073] | 2080 [2013, 2088] | 0 [0, 152] | 590 [585, 592] |
| xcd1 | urand | 38 | 1807 [1566, 1817] | - | 1924 [1663, 1949] | 2052 [1684, 2082] | 152 [38, 266] | 627 [471, 634] |
| xcd2 | zero | 38 | 2021 [1998, 2023] | - | 2024 [2013, 2036] | 2080 [2078, 2088] | 38 [38, 38] | 585 [578, 611] |
| xcd2 | urand | 38 | 1827 [1813, 1852] | - | 1866 [1843, 1895] | 2080 [2079, 2088] | 38 [38, 38] | 630 [623, 647] |
| xcd3 | zero | 38 | 2013 [1986, 2034] | - | 2062 [2042, 2066] | 2081 [2081, 2089] | 0 [0, 19] | 597 [584, 613] |
| xcd3 | urand | 38 | 1813 [1620, 1819] | - | 1933 [1712, 1934] | 2083 [1742, 2083] | 38 [38, 266] | 630 [503, 638] |
| xcd4 | zero | 38 | 2007 [2007, 2021] | - | 2021 [2012, 2026] | 2084 [2077, 2086] | 38 [38, 38] | 587 [574, 609] |
| xcd4 | urand | 38 | 1840 [1808, 1859] | - | 1873 [1864, 1894] | 2081 [2077, 2086] | 38 [38, 38] | 627 [624, 645] |
| xcd5 | zero | 38 | 2022 [2013, 2025] | - | 2062 [2062, 2068] | 2088 [2080, 2093] | 0 [0, 0] | 599 [588, 621] |
| xcd5 | urand | 38 | 1762 [1746, 1788] | - | 1888 [1858, 1921] | 1935 [1922, 2009] | 266 [266, 266] | 607 [572, 612] |
| xcd6 | zero | 38 | 2015 [2005, 2021] | - | 2024 [2021, 2036] | 2086 [2077, 2087] | 38 [38, 38] | 585 [583, 614] |
| xcd6 | urand | 38 | 1788 [1785, 1836] | - | 1826 [1814, 1877] | 2077 [2050, 2086] | 38 [38, 152] | 626 [625, 631] |
| xcd7 | zero | 38 | 2023 [2004, 2032] | - | 2062 [2052, 2062] | 2080 [2073, 2088] | 0 [0, 133] | 599 [593, 618] |
| xcd7 | urand | 38 | 1741 [1630, 1760] | - | 1852 [1736, 1878] | 1896 [1757, 2038] | 266 [266, 266] | 571 [513, 616] |

## Whole-XCD load: clock change of each XCD against idle (MHz, median over its 38 CUs), and board power

| arm | data | XCD 0 | XCD 1 | XCD 2 | XCD 3 | XCD 4 | XCD 5 | XCD 6 | XCD 7 | board W | PPT share | hotspot C | thermal share (socket / VR / HBM / PROCHOT) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| xcd0 | zero | -68 [-68, -64] | -45 [-47, -45] | -1 [-1, -1] | -1 [-1, -1] | +0 [-0, +0] | +0 [-1, +1] | +0 [+0, +1] | +0 [-0, +0] | 584 [581, 609] | 0.00 [0.00, 0.00] | 60 [60, 71] | 0.00 [0.00, 0.00] / 0.00 [0.00, 0.00] / 0.00 [0.00, 0.00] / 0.00 [0.00, 0.00] |
| xcd0 | urand | -242 [-242, -223] | -186 [-193, -175] | -2 [-2, -1] | -1 [-3, -1] | +0 [-0, +0] | +0 [-0, +0] | +0 [-0, +1] | +0 [-1, +0] | 632 [626, 653] | 0.00 [0.00, 0.00] | 68 [66, 76] | 0.00 [0.00, 0.00] / 0.00 [0.00, 0.00] / 0.00 [0.00, 0.00] / 0.00 [0.00, 0.00] |
| xcd1 | zero | +0 [-90, +2] | -50 [-139, -45] | +2 [-72, +2] | +2 [-73, +2] | +1 [-75, +2] | +2 [-75, +2] | +2 [-75, +3] | +2 [-76, +2] | 590 [585, 592] | 0.00 [0.00, 0.00] | 62 [59, 77] | 0.13 [0.00, 0.26] / 0.00 [0.00, 0.00] / 0.00 [0.00, 0.00] / 0.00 [0.00, 0.00] |
| xcd1 | urand | -153 [-397, -127] | -259 [-500, -243] | -34 [-403, +5] | -35 [-402, +3] | -36 [-403, +4] | -35 [-405, +4] | -33 [-405, +4] | -36 [-405, +4] | 627 [471, 634] | 0.00 [0.00, 0.01] | 70 [66, 79] | 0.23 [0.00, 0.46] / 0.00 [0.00, 0.00] / 0.00 [0.00, 0.00] / 0.00 [0.00, 0.00] |
| xcd2 | zero | -1 [-1, -1] | -1 [-1, -0] | -63 [-68, -60] | -45 [-48, -44] | -0 [-0, +0] | -0 [-0, +0] | +1 [+0, +1] | -0 [-0, +0] | 585 [578, 611] | 0.00 [0.00, 0.00] | 60 [58, 71] | 0.00 [0.00, 0.00] / 0.00 [0.00, 0.00] / 0.00 [0.00, 0.00] / 0.00 [0.00, 0.00] |
| xcd2 | urand | -2 [-2, -2] | -1 [-1, -0] | -239 [-268, -233] | -195 [-225, -185] | +0 [+0, +0] | +0 [-0, +0] | +0 [+0, +1] | +0 [+0, +0] | 630 [623, 647] | 0.00 [0.00, 0.00] | 67 [65, 76] | 0.00 [0.00, 0.00] / 0.00 [0.00, 0.00] / 0.00 [0.00, 0.00] / 0.00 [0.00, 0.00] |
| xcd3 | zero | +2 [-9, +2] | +2 [-8, +2] | +2 [-27, +4] | -47 [-81, -46] | +2 [-9, +2] | +2 [-8, +2] | +2 [-10, +2] | +1 [-10, +2] | 597 [584, 613] | 0.00 [0.00, 0.00] | 63 [58, 75] | 0.07 [0.00, 0.13] / 0.00 [0.00, 0.00] / 0.00 [0.00, 0.00] / 0.00 [0.00, 0.00] |
| xcd3 | urand | +4 [-351, +4] | +4 [-348, +4] | -152 [-339, -132] | -262 [-448, -248] | +4 [-352, +5] | +4 [-354, +5] | +4 [-357, +4] | +3 [-358, +3] | 630 [503, 638] | 0.00 [0.00, 0.01] | 70 [65, 78] | 0.22 [0.00, 0.44] / 0.00 [0.00, 0.00] / 0.00 [0.00, 0.00] / 0.00 [0.00, 0.00] |
| xcd4 | zero | -0 [-0, +0] | -0 [-0, +0] | +0 [-1, +2] | +0 [+0, +2] | -69 [-72, -67] | -48 [-51, -45] | -0 [-0, +0] | -1 [-1, -0] | 587 [574, 609] | 0.00 [0.00, 0.00] | 62 [57, 71] | 0.00 [0.00, 0.00] / 0.00 [0.00, 0.00] / 0.00 [0.00, 0.00] / 0.00 [0.00, 0.00] |
| xcd4 | urand | +0 [-1, +0] | -0 [-1, +1] | -1 [-1, -0] | +0 [-1, +0] | -248 [-268, -220] | -195 [-207, -169] | -1 [-3, -1] | -1 [-3, -1] | 627 [624, 645] | 0.00 [0.00, 0.00] | 68 [64, 76] | 0.03 [0.00, 0.05] / 0.00 [0.00, 0.00] / 0.00 [0.00, 0.00] / 0.00 [0.00, 0.00] |
| xcd5 | zero | +2 [+1, +2] | +1 [+1, +2] | +2 [+2, +4] | +2 [+2, +4] | +2 [+2, +5] | -47 [-50, -46] | +2 [+2, +3] | +2 [+1, +2] | 599 [588, 621] | 0.00 [0.00, 0.00] | 65 [60, 73] | 0.00 [0.00, 0.00] / 0.00 [0.00, 0.00] / 0.00 [0.00, 0.00] / 0.00 [0.00, 0.00] |
| xcd5 | urand | -152 [-165, -68] | -151 [-161, -68] | -146 [-164, -67] | -144 [-164, -68] | -190 [-218, -158] | -307 [-326, -276] | -154 [-163, -65] | -157 [-168, -67] | 607 [572, 612] | 0.00 [0.00, 0.00] | 71 [69, 78] | 0.23 [0.22, 0.25] / 0.00 [0.00, 0.00] / 0.00 [0.00, 0.00] / 0.00 [0.00, 0.00] |
| xcd6 | zero | +0 [-0, +1] | +0 [-0, +0] | +0 [-0, +0] | +0 [+0, +0] | -1 [-2, -1] | -0 [-1, -0] | -62 [-67, -60] | -46 [-47, -44] | 585 [583, 614] | 0.00 [0.00, 0.00] | 61 [61, 71] | 0.00 [0.00, 0.00] / 0.00 [0.00, 0.00] / 0.00 [0.00, 0.00] / 0.00 [0.00, 0.00] |
| xcd6 | urand | +0 [-35, +1] | -0 [-35, +1] | -0 [-36, -0] | +0 [-35, +0] | -3 [-38, -1] | -1 [-37, -0] | -283 [-298, -239] | -241 [-255, -203] | 626 [625, 631] | 0.00 [0.00, 0.00] | 67 [67, 78] | 0.05 [0.00, 0.10] / 0.00 [0.00, 0.00] / 0.00 [0.00, 0.00] / 0.00 [0.00, 0.00] |
| xcd7 | zero | +2 [-14, +2] | +2 [-14, +2] | +2 [-14, +2] | +2 [-14, +2] | +1 [-14, +2] | +2 [-14, +2] | +3 [-12, +4] | -48 [-66, -45] | 599 [593, 618] | 0.00 [0.00, 0.00] | 64 [61, 75] | 0.00 [0.00, 0.00] / 0.00 [0.00, 0.00] / 0.00 [0.00, 0.00] / 0.00 [0.00, 0.00] |
| xcd7 | urand | -188 [-328, -40] | -185 [-326, -41] | -190 [-332, -40] | -188 [-329, -41] | -193 [-331, -40] | -188 [-332, -39] | -222 [-329, -194] | -339 [-439, -308] | 571 [513, 616] | 0.00 [0.00, 0.01] | 71 [69, 78] | 0.30 [0.15, 0.46] / 0.00 [0.00, 0.00] / 0.00 [0.00, 0.00] / 0.00 [0.00, 0.00] |
