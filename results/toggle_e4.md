# E4: decode GEMV and MMA+GEMV co-location with real weights

Job 28423 (priority, 2 boards: 0000:1B:00.0 and 0000:52:00.0, driver 620.70.06, 1000 W cap). Smoke job 28422.
Data in /scratch/garv901/b200pl/data/e4_28423, weights in /scratch/garv901/b200pl/data/e4_weights.
Code: toggle/e4/ (prep_weights.py, gemv.cu, schedule_w.cu = kernel/schedule.cu + env WFILL, coloc_cfg.py, job.sh, analyze.py).
Reproduce: `.venv/bin/python -I toggle/e4/prep_weights.py <wdir>`; `sbatch -p priority --time=00:25:00 --gres=gpu:2 toggle/e4/job.sh`;
`.venv/bin/python -I toggle/e4/analyze.py <data dir> results/fig/toggle_e4`.

## Weights

| data | 1 bits | toggles, same bit of consecutive 32 B sectors |
|---|---|---|
| Qwen3-8B bf16 linear weights | 0.546 | 0.355 |
| own fp8 e4m3 (scale per 128) | 0.597 | 0.408 |
| Qwen3-30B-A3B-FP8, Qwen's own e4m3 bytes | 0.550 | 0.430 |
| own fp4 e2m1 (pow-2 scale per 32) | 0.426 | 0.479 |
| random bytes | 0.500 | 0.500 |

The smaller the format, the closer real weights are to random bits (fp4 at 0.48 of 0.50).

## Findings

1. **Decode GEMV pays about +250 W for real weights vs zero bytes, the same as random bytes.** bf16 at 5.9-6.0 TB/s: zero 743 W,
   real 994 W, random 993 W. Real and random both run on the 1000 W cap (reason 0x4), with the SM clock down from 1965 MHz to 1866 / 1800 MHz.
   The HBM rail is +52 W (real) vs +56 W (random). fp8 is the same: real +226 W, Qwen's shipped bytes +221 W, random +235 W, all capped.
2. **Bandwidth and tokens/s do not move.** The GEMV is memory bound, so the clock loss on the cap costs no throughput:
   bf16 ≈ 360 tok/s and fp8 ≈ 660 tok/s equivalent for Qwen3-8B at batch 1 on one board, within ±2 % across data (the real bf16 cell at
   6.03 vs 5.89 TB/s is within run-to-run noise). The data cost is energy: about 33 % more board J/token for real weights than for zero bytes.
3. **fp4: the gap between real and random opens** (real +137 W, random +187 W vs zero, not capped). Caveat: my fp4 kernel converts too slowly
   (2.2 TB/s, compute bound), so this is power at a lower byte rate, not a production fp4 decode.
4. **Co-location with real weights: the gain is lower than with zero W, and close to the random-fill qgk numbers.**
   L2 GEMV co-runner (S96-Z), urand MMA: +7.3 % (zero W), +4.6 % (real W), +5.1 % (random W). Cap part +7.8 / +5.1 / +5.7 %.
   HBM GEMV (S64-Y): +8.7 / +3.3 / +4.4 %; cap part −2.1 / −4.5 / −5.3 %. So the random fill used in qgk (job 25766: +5.4 %, cap part +5.9 %)
   is a fair stand-in for real weights, within ~1 point; zero weights would overstate the gain by 3-5 points.

![GEMV power](fig/toggle_e4/gemv_power.png)
![co-location gain](fig/toggle_e4/coloc_gain.png)

## Caveats

- 2 boards, 2 passes per GEMV cell (n = 4), 4 rounds per co-location arm (n = 8). Board W sd 5-17 W (fp4 random 46 W).
- Real bf16 W in schedule_w is 8 GiB of Qwen3-8B linear weights in file order; Z (L2) reads only the first 32 MB (layer-0 projections).
- Weight scales come from the same weights; fp8/fp4 zero and random cells use scale 1.
- A random MMA operand still sets the cap; the GEMV weights change how much of the cap the GEMV takes.

## Tables (analyze.py output)

## Decode GEMV (4 GiB W, K = 4096)

boards: ['0000:1B:00.0', '0000:52:00.0']

| fmt | data | GB/s | Gweights/s | tok/s Qwen3-8B | board W | sd | vs zero | HBM rail W | vs zero | SM MHz | HBM C | reasons | pJ/B (board) | check | n |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bf16 | zero | 5889 | 2945 | 359 | 742.8 | 16.9 | +0.0 | 216.6 | +0.0 | 1965 | 57.0 | 0x0 | 126.1 | 0.0e+00 | 4 |
| bf16 | rand | 5812 | 2906 | 354 | 993.4 | 8.6 | +250.6 | 273.0 | +56.4 | 1800 | 69.3 | 0x4 | 170.9 | 0.0e+00 | 4 |
| bf16 | real | 6031 | 3016 | 368 | 994.0 | 6.0 | +251.2 | 268.6 | +52.0 | 1866 | 67.8 | 0x4 | 164.8 | 6.8e-09 | 4 |
| fp8 | zero | 5495 | 5328 | 665 | 755.4 | 5.8 | +0.0 | 209.8 | +0.0 | 1965 | 58.9 | 0x0 | 137.5 | 0.0e+00 | 4 |
| fp8 | rand | 5424 | 5259 | 656 | 990.8 | 14.8 | +235.4 | 259.4 | +49.6 | 1799 | 69.1 | 0x4 | 182.7 | 0.0e+00 | 4 |
| fp8 | real | 5442 | 5277 | 659 | 981.8 | 13.3 | +226.4 | 256.8 | +46.9 | 1824 | 67.5 | 0x4 | 180.4 | 1.1e-06 | 4 |
| fp8 | qwen | 5465 | 5300 | 661 | 976.0 | 5.1 | +220.6 | 257.0 | +47.2 | 1826 | 66.8 | 0x4 | 178.6 | 3.5e-06 | 4 |
| fp4 | zero | 2217 | 4172 | 524 | 532.8 | 6.9 | +0.0 | 112.7 | +0.0 | 1965 | 48.9 | 0x0 | 240.3 | 0.0e+00 | 4 |
| fp4 | rand | 2216 | 4172 | 524 | 719.9 | 46.4 | +187.2 | 136.0 | +23.3 | 1965 | 53.8 | 0x0 | 324.8 | 0.0e+00 | 4 |
| fp4 | real | 2216 | 4172 | 524 | 669.9 | 11.7 | +137.1 | 135.2 | +22.6 | 1965 | 53.3 | 0x0 | 302.2 | 1.9e-06 | 4 |

## Co-location (MMA + GEMV, qgk arms), median over rounds and boards

| GEMV W | arm | MMA data | total ms | board W | MMA clock | GEMV clock | n |
|---|---|---|---|---|---|---|---|
| real | Ap-Y | urand | 1007.5 | 967 | 1558 | 1648 | 8 |
| real | Ap-Y | zero | 898.1 | 673 | 1849 | 1803 | 8 |
| real | Ap-Z | urand | 1015.3 | 870 | 1559 | 1907 | 8 |
| real | Ap-Z | zero | 897.1 | 590 | 1849 | 1963 | 8 |
| real | S64-Y | urand | 975.6 | 991 | 1512 | 1545 | 8 |
| real | S64-Y | zero | 830.5 | 766 | 1786 | 1852 | 8 |
| real | S96-Z | urand | 971.0 | 991 | 1716 | 1544 | 8 |
| real | S96-Z | zero | 901.8 | 596 | 1848 | 1852 | 8 |
| rnz | Ap-Y | urand | 1003.9 | 968 | 1563 | 1729 | 8 |
| rnz | Ap-Y | zero | 897.3 | 652 | 1849 | 1914 | 8 |
| rnz | Ap-Z | urand | 1012.0 | 879 | 1562 | 1909 | 8 |
| rnz | Ap-Z | zero | 897.1 | 552 | 1849 | 1964 | 8 |
| rnz | S64-Y | urand | 961.4 | 967 | 1533 | 1566 | 8 |
| rnz | S64-Y | zero | 813.4 | 747 | 1833 | 1853 | 8 |
| rnz | S96-Z | urand | 962.5 | 992 | 1730 | 1564 | 8 |
| rnz | S96-Z | zero | 901.8 | 541 | 1848 | 1852 | 8 |
| zero | Ap-Y | urand | 1005.1 | 929 | 1558 | 1887 | 8 |
| zero | Ap-Y | zero | 897.3 | 608 | 1849 | 1964 | 8 |
| zero | Ap-Z | urand | 1013.1 | 831 | 1558 | 1911 | 8 |
| zero | Ap-Z | zero | 897.5 | 514 | 1849 | 1964 | 8 |
| zero | S64-Y | urand | 924.3 | 961 | 1609 | 1564 | 8 |
| zero | S64-Y | zero | 807.9 | 681 | 1848 | 1853 | 8 |
| zero | S96-Z | urand | 943.8 | 1011 | 1764 | 1557 | 8 |
| zero | S96-Z | zero | 901.2 | 511 | 1850 | 1854 | 8 |

| GEMV W | co-runner | gain urand MMA | gain zero MMA | cap part |
|---|---|---|---|---|
| real | Y (S64) | +3.3 % | +8.1 % | -4.5 % |
| real | Z (S96) | +4.6 % | -0.5 % | +5.1 % |
| rnz | Y (S64) | +4.4 % | +10.3 % | -5.3 % |
| rnz | Z (S96) | +5.1 % | -0.5 % | +5.7 % |
| zero | Y (S64) | +8.7 % | +11.1 % | -2.1 % |
| zero | Z (S96) | +7.3 % | -0.4 % | +7.8 % |

