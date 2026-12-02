# Doc figures and numbers

The doc: "The Missing Term in Speed of Light: Power Capping on Modern GPUs" (draft of December 2026). It replaces the earlier blog
for these claims; `results/blog_figs.md` gives the numbers of the earlier blog (with other thresholds, see below).

Scripts (figures in `results/fig/doc/`, numbers in `results/fig/doc/numbers_*.json`):

```
cd analysis
LM_DATA=/scratch/$USER/b200pl/data:<dir of the older jobs> python doc_figs.py              # sections 1-5
LM_DATA=/scratch/$USER/b200pl/data python doc_figs_colocation.py                           # section 6
```

`doc_figs.py` needs the older jobs l1 (24360) and wa (24580) for Figure 4, so LM_DATA must list both data directories.
`doc_figs_colocation.py` reads the tables of `results/schedule_gemv.md` (from `schedule_gemv.py`) and, for the energy figure, the raw rows of set qgk.

## Thresholds

- "Max clock" in the recovery numbers is 1965 MHz, the clock of an idle SM. 1852 MHz is the clock under full MMA load without the cap
  (the zero-data level, 1851 MHz here). The peak 2.25 PFLOP/s = 148 SMs x 8192 FLOP/cycle x 1852 MHz.
- "To 95 %": the median clock (over runs) stays at or above 0.95 x 1965 = 1867 MHz from that time on.
- "Back to max" / "all the way back": the median clock stays at or above 1950 MHz from that time on. `results/blog_figs.md` gives
  the same quantity as the median of single runs (105.0 and 103.8 ms for the 50 and 100 ms bursts), so it is not the same number.

## Figures

| Doc figure | File | Data |
|---|---|---|
| 1 | `fig0_2_throughput.png` (`fig0_kernel.png`: with the pseudocode) | set t2 (job 24635), 16 runs per length |
| 2 | `fig1_2_two_stages_recovery.png` (`fig1_two_stages.png`: the burst only) | t2, 100 ms |
| 3 | `fig2_1_recovery.png` | t2, 20 / 50 / 100 ms |
| 4 | `fig4_1_sm_count_recovery.png` (`fig4_sm_count.png`: the burst only) | l1 (24360), wa (24580), 500 ms |
| 5 | `fig10_3_gemv_clock_throughput_overlay.png` (also `fig7_*`, `fig8_*`, `fig9_*`, `fig10_*`) | gv10 (25717, 25718), gv2_smoke (25723) |
| 6 | `fig0_coloc_schematic.png` | qgk (25766), Ap-Z and S96-Z medians |
| 7 | `fig2_2_l2_coloc_sweep.png` | qgk, median [min, max] over 7 boards |
| 9 (text: "Figure 10") | `fig4_l2_time_energy.png` | qgk raw rows, 35 launches per arm pooled, 95 % bootstrap bars |

## Numbers

| Section | Quantity | Doc | Script value | Source |
|---|---|---|---|---|
| 1 | bf16 peak | 2.25 PFLOP/s | 2245 TFLOP/s | `doc_figs.py` fig0 |
| 1 | zero data, 20 / 50 / 100 / 500 ms | at the peak | 2239 / 2241 / 2242 / 2244 TFLOP/s | fig0 |
| 1, 3 | random data, 20 / 50 / 100 / 500 ms | -5 / - / -10 / -15 % | 2126 / 2117 / 2013 / 1906 TFLOP/s (-5.3 / -5.7 / -10.3 / -15.1 %) | fig0 |
| 2 | short spike on 148 SMs | ~1300 W random, < 600 W zero | 1310 W, 586 W | `results/thresholds_by_sm_count.md` |
| 2 | HBM clock under the cap | not lowered | 3996 MHz in all samples | `results/hbm_clock.md` |
| 3 | big step down | ~40 ms | 40.4 ms (the "1st step" of `results/limits_single_burst.md`) | `limits_single_burst.py` |
| 3 | start dip | ~2 ms, also with zero data | 0-2 ms | `results/limits_single_burst.md`, `results/cross_domain_throttle.md` |
| 3 | 500 ms "third step" | - | the "2nd step" of `results/limits_single_burst.md`, at about 400 ms | `limits_single_burst.py` |
| 3 | 100 ms spike: to 95 % | 61 ms | 61.0 ms | fig1_1, fig2 |
| 3 | 50 ms spike: to 95 % / all the way | 48 / ~104 ms | 48.0 / 103.9 ms | fig2 |
| 3 | 100 ms spike: all the way | ~104 ms | 103.6 ms | fig2 |
| 3 | 20 ms spike | < 1 ms | 0.0 ms to 95 %, 0.15 ms to 1950 MHz | fig2 |
| 4 | 96 SMs | under 1000 W, back at once | 933 W (20 ms burst); 1845 MHz at 420-480 ms; 0 ms | `results/thresholds_by_sm_count.md`; fig4_1 |
| 4 | to 95 % after 500 ms: 104 / 120 / 136 / 148 SMs | legend | 0 / 35 / 53 / 62 ms | fig4_1 |
| 4 | 112 SMs against 148 | ~85 % | 0.856 (40-400 and 400-1200 ms) | `doc_figs.py` sm_share |
| 5 | clock 100-110 ms after the spike | ~1680 MHz vs 1965 | 1684 (HBM run), 1680 (L2 run) vs 1964 MHz | fig7, fig8 |
| 5 | HBM GEMV | 7.42 vs 7.48 TB/s | 7.421 vs 7.476 TB/s (-0.73 %) | fig7; `results/gemv_after_burst.md` |
| 5 | L2 GEMV | 10.8 vs 12.6 TB/s, 7.3 ms | 10.80 vs 12.64 TB/s (-14.5 %), 7.25 ms | fig8, fig10 |
| 5 | back to 1950 MHz after the spike | L2 101 ms, HBM 200 ms, idle 104 ms | 101.5, 199.6; idle 103.6 (t2) | fig9; fig2. In the same job (gvi) idle is 106 ms (`results/gemv_after_burst.md`) |
| 6 | zero data, every split | 895-900 ms | 894.6-899.5 ms | `doc_figs_colocation.py` derived |
| 6 | cap adds: sequential / 64-96 SMs | 124 / 64-79 ms | 123.8 / 79.4, 69.2, 64.2 ms | derived |
| 6 | MMA clock S96 vs sequential | 1723 vs 1548 MHz | 1723 vs 1548 MHz | `results/schedule_gemv.md` |
| 6 | MMA work per ms per SM, S96 | ~11 % more | +11.2 % (S64 +9.2, S80 +10.6) | derived |
| 6 | totals S112 / S128 / S64 | 993 / 1007 / 978 ms | 993.4 / 1006.6 / 978.3 ms | derived |
| 6 | best split | 96, 5.4 % sooner | S96 +5.39 % (S80 +5.30 %) | `results/schedule_gemv.md` gain table |
| 6 | L2 GEMV rate per SM | ~79 GB/s, 16-148 SMs | 79.4-79.5 GB/s (qgs) | `results/schedule_gemv.md` |
| 6 | energy 64-112 / 128 SMs | +4-6 % / ~2 % | +4.1 / 5.0 / 5.2 / 5.7 % / +2.1 % (pooled) | `doc_figs_colocation.py` energy |
| 6 | mean power sequential / colocated | ~880 / ~980 W | 882.8 / 978.8 (S96), 975.7 (S80) W | energy (pooled) |
| 6 | S112 against S80 / S96 | 955 vs 980 W, 994 vs 966 ms | 954.7 W; 994.2 vs 965.6 / 966.8 ms (pooled means) | energy (pooled) |

The section 6 times in the text are medians over the 7 boards (993.4 ms for S112), but the energy paragraph uses
the pooled means of 35 launches (994.2 ms). The two statistics differ by up to 3 ms.

## Script output

The full output of both scripts (the clock traces are in the JSON files):

```
doc_figs_colocation.py
Doc section 6 (L2 GEMV, qgk medians over 7 boards):
  arm     urand ms  zero ms  cap adds ms  gain (board median) %  MMA clock  MMA work/ms/SM vs seq %
  S64-Z      978.3    898.9         79.4                 +4.04       1692                     +9.2
  S80-Z      966.0    896.8         69.2                 +5.30       1715                    +10.6
  S96-Z      962.8    898.6         64.2                 +5.39       1723                    +11.2
  S112-Z     993.4    899.5         93.9                 +2.33       1665                     +7.1
  S128-Z    1006.6    894.7        111.9                 +1.27       1606                     +3.5
  Ap-Z      1018.4    894.6        123.8                 +0.00       1548                     +0.0

Pooled launches (7 boards x 5 rounds), random data: mean time, mean power, energy and speed-up against Ap-Z:
  Ap-Z     1017.3 ms   882.8 W    898.1 J
  S64-Z     978.0 ms   956.1 W    935.1 J  faster +4.01 %  energy +4.12 %
  S80-Z     966.8 ms   975.7 W    943.3 J  faster +5.22 %  energy +5.03 %
  S96-Z     965.6 ms   978.8 W    945.1 J  faster +5.35 %  energy +5.24 %
  S112-Z    994.2 ms   954.7 W    949.2 J  faster +2.32 %  energy +5.70 %
  S128-Z   1004.5 ms   912.5 W    916.5 J  faster +1.28 %  energy +2.06 %

doc_figs.py (sm_share)
MMA throughput of n SMs / 148 SMs under the cap (windows 0-40, 40-400, 400-1200 ms):
   96: 0.678, 0.763, 0.778
  104: 0.734, 0.817, 0.817
  112: 0.790, 0.856, 0.856
  120: 0.847, 0.892, 0.886
  128: 0.902, 0.918, 0.918
  136: 0.950, 0.948, 0.953
  144: 0.983, 0.984, 0.985
  148: 1.000, 1.000, 1.000
```
