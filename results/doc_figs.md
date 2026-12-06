# Doc figures and numbers

The doc: "The Missing Term in Speed of Light: Power Capping on Modern GPUs" (version of 2026-12-03). It replaces the earlier blog
for these claims; `results/blog_figs.md` gives the numbers of the earlier blog (with other thresholds, see below).

## How to make every figure and number

On the study data (figures in `results/fig/doc/`, numbers in `results/fig/doc/numbers_*.json`):

```
make cfg                      # the loaders read cfg/ for rows without a .cfg file
cd analysis
LM_DATA=/scratch/$USER/b200pl/data:<dir of the older jobs> python doc_figs.py     # up to Observation 4
LM_DATA=/scratch/$USER/b200pl/data python doc_figs_colocation.py                  # case study
```

`doc_figs.py` needs the older jobs l1 (24360) and wa (24580) for Figure 4, so LM_DATA lists both data directories.

On your own data (in a copy of the repository: the scripts write over `results/fig/doc/`):

1. Run the sets `t2 l1 wa gv2_smoke gv10 gv10u k` (4 GPUs, about 40 min) and `qgk qgs` (8 GPUs; `schedule_gemv.py`
   also reads `qgabA qgabB qgo qgy qgt`, about 25 min for all). See README.md, Build and run.
2. Set `JOB_<SET>` for each set. A comma-separated list pools several jobs, for example jobs with fewer GPUs each.
3. Write the two tables that the figure scripts read, then make the figures:

   ```
   cd analysis
   python mma_per_cycle_by_sm_count.py > my_mma_per_cycle.md      # set k: "112 SMs give about 85 %"
   python schedule_gemv.py > my_schedule_gemv.md                  # qg* sets: the case study
   MMA_PER_CYCLE_MD=my_mma_per_cycle.md python doc_figs.py
   SCHEDULE_GEMV_MD=my_schedule_gemv.md python doc_figs_colocation.py
   ```

Check: this path on the data of an independent rerun (6 boards, jobs 26368-26387) gave S96 +5.52 %, cap adds 122.7 ms
(sequential), and 0.86 for 112 SMs against 148.

## Thresholds

- "Max clock" in the recovery numbers is 1965 MHz, the clock of an idle SM. 1852 MHz is the clock under full MMA load without the cap
  (the zero-data level, 1851 MHz here). The peak 2.25 PFLOP/s = 148 SMs x 8192 FLOP/cycle x 1852 MHz.
- "To 95 %": the median clock (over runs) stays at or above 0.95 x 1965 = 1867 MHz from that time on.
- "Back to max" / "all the way back": the median clock stays at or above 1950 MHz from that time on. `results/blog_figs.md` gives
  the same quantity as the median of single runs (105.0 and 103.8 ms for the 50 and 100 ms bursts), so it is not the same number.

## Figures

| Doc figure | File | Data |
|---|---|---|
| 1 | `fig0_3_throughput.png` (`fig0_2`: peak labelled "spec"; `fig0_kernel`: with the pseudocode) | set t2 (job 24635), 16 runs per length; 500 ms: l1, wa |
| 2 | `fig1_3_two_stages_step.png` (`fig1_2`: the earlier layout) | t2, 100 ms |
| 3 | `fig2_5_recovery_labeled.png` (`fig2_1`: the earlier layout) | t2, 20 / 50 / 100 ms |
| 4 | `fig4_1_sm_count_recovery.png` (`fig4_sm_count.png`: the spike only) | l1 (24360), wa (24580), 500 ms |
| 5 | `fig10_6_gemv_clock_throughput_twin_axes.png` (`fig10_3` to `fig10_5`: relative to the zero-data run) | gv10 (25717, 25718) |
| 6 | `fig0_coloc_schematic.png` | qgk (25766), Ap-Z and S96-Z medians |
| 7 | `fig2_2_l2_coloc_sweep.png` | qgk, median [min, max] over 7 boards |

`fig4_l2_time_energy.png` (energy against speed-up) was in the doc of 2026-12-01 and is not in the current one.
The script still makes it; its numbers are in the script output below.

## Numbers

| Doc section | Quantity | Doc | Script value | Source |
|---|---|---|---|---|
| Tensor cores | bf16 peak | 2.25 PFLOP/s | 2245 TFLOP/s | `doc_figs.py` fig0 |
| Tensor cores | zero data, 20 / 50 / 100 / 500 ms | at the peak | 2239 / 2241 / 2242 / 2244 TFLOP/s | fig0 |
| Obs. 1 | random data, 20 / 100 ms | -5 / -10 % | 2126 / 2013 TFLOP/s (-5.3 / -10.3 %) | fig0 |
| Tensor cores | MMA spike on 148 SMs | ~1300 W random, < 600 W zero | 1310 W, 586 W | `results/thresholds_by_sm_count.md` |
| Obs. 1 | big step down | after ~40 ms | median 37.7 ms over 16 runs (25-75 %: 36.4-40.8 ms) | fig1_3 |
| Obs. 1 | start dip | brief, also with zero data | 0-2 ms | `results/limits_single_burst.md`, `results/cross_domain_throttle.md` |
| Obs. 2 | 100 ms spike: to 95 % / all the way | 61 / ~104 ms | 61.0 / 103.6 ms | fig1_3, fig2 |
| Obs. 2 | 50 ms spike: to 95 % / all the way | 48 / ~104 ms | 48.0 / 103.9 ms | fig2 |
| Obs. 2 | 20 ms spike | < 1 ms | 0.0 ms to 95 %, 0.15 ms to 1950 MHz | fig2 |
| Obs. 3 | 96 SMs | under 1000 W, back at once | 933 W (20 ms spike); 1845 MHz at 420-480 ms; 0 ms | `results/thresholds_by_sm_count.md`; fig4_1 |
| Obs. 3 | to 95 % after 500 ms: 96 / 104 / 120 / 136 / 148 SMs | legend | 0 / 0 / 35 / 53 / 62 ms | fig4_1 |
| Obs. 3, Lessons | 112 SMs against 148 | ~85 % with ~76 % of the SMs | 0.856 (40-400 and 400-1200 ms); 112 / 148 = 0.757 | `doc_figs.py` sm_share |
| Obs. 4 | SM clock at the GEMV start | ~15 % low | -14.4 % (HBM run), -14.5 % (L2 run), 100-110 ms after the spike start | fig10_3 |
| Obs. 4 | HBM GEMV | almost full speed | 7.42 TB/s (first 10 ms) vs 7.45 TB/s after a zero-data spike | fig10_6 |
| Obs. 4 | HBM GEMV: SM clock back to max | when the GEMV stops, 200 ms after the spike | 199.6 ms after the spike end | fig10_6 |
| Obs. 4 | L2 GEMV | ~15 % slow at the start | 10.80 vs 12.63 TB/s (-14.5 %) | fig10_6 |
| Obs. 4 | L2 GEMV: SM clock back to max | ~100 ms after the spike | 101.5 ms after the spike end | fig10_6 |
| Case study | zero data, every split | sequential is about the fastest | 894.6 ms (sequential); 894.7-899.5 ms for the splits | `doc_figs_colocation.py` derived |
| Case study | cap adds: sequential / 64-96 SMs | 124 / 64-79 ms | 123.8 / 79.4, 69.2, 64.2 ms | derived |
| Case study | MMA work per ms per SM, S96 | ~11 % more | +11.2 % (S64 +9.2, S80 +10.6) | derived |
| Case study | total, 64 SMs | 978 ms | 978.3 ms | derived |
| Case study | best split | 96, 5.4 % sooner | S96 +5.39 % (S80 +5.30 %) | `results/schedule_gemv.md` gain table |

The case-study times are medians over the 7 boards. The pooled means of the 35 launches per arm (below) differ by up to 3 ms.

## Script output

```
doc_figs_colocation.py
Case study (L2 GEMV, qgk medians over 7 boards):
  arm     urand ms  zero ms  cap adds ms  gain (board median) %  MMA clock  MMA work/ms/SM vs seq %
  S64-Z      978.3    898.9         79.4                 +4.04       1692                     +9.2
  S80-Z      966.0    896.8         69.2                 +5.30       1715                    +10.6
  S96-Z      962.8    898.6         64.2                 +5.39       1723                    +11.2
  S112-Z     993.4    899.5         93.9                 +2.33       1665                     +7.1
  S128-Z    1006.6    894.7        111.9                 +1.27       1606                     +3.5
  Ap-Z      1018.4    894.6        123.8                 +0.00       1548                     +0.0

Pooled launches (7 boards, 35 launches per arm), random data: mean time, mean power, energy and speed-up against Ap-Z:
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
