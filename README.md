# B200 power limits

This repository holds the microbenchmarks, the test harness, and the analysis for a study of the B200 power limit (1000 W, 148 SMs).
The study finds when the GPU decreases its SM clock during heavy work.
It also measures the decrease in speed for each limit, and how long the decrease stays after the heavy work stops.
All work is synthetic. The kernels record the SM clock inside the kernel at 0.1 ms intervals.

Each number in the blog and in the doc ("The Missing Term in Speed of Light: Power Capping on Modern GPUs") comes from a script in `analysis/`.
Most scripts have a result file in `results/` with the same name.
`results/blog_figs.md` gives the numbers that the earlier blog takes from its figures. `results/doc_figs.md` maps each number of the doc to its script.

## Layout

| Path | Contents |
|---|---|
| `kernel/README.md` | How each kernel makes its load, where the clock probe is, and how we get the numbers. |
| `kernel/burst.cu` | The burst kernel. It plays a schedule of timed phases. Warp 0 issues MMA, warp 1 records the clock, warps 2-7 do light work. |
| `kernel/schedule.cu` | The schedule kernel. A phase ends when the SM completes a fixed quantity of work, so two schedules of the same work can be compared. Light work: copy, FFMA, pointer chase, and the HBM and L2 GEMV. |
| `kernel/clock_domains.cu` | The clock-domain test. It runs MMA on one SM and records the clock of each SM. |
| `kernel/common.cuh` | Host code for the burst and schedule kernels: NVML sampler, device setup, clock-domain map, config parser. |
| `kernel/ridge/` | The ridge-point kernel (`ridge.cu`) and its study copies for the work below the ridge. |
| `harness/configs.py` | The config sets. The seeds give the same configs as the jobs in `results/`. |
| `harness/job.sh`, `harness/run.sh` | The Slurm entry and the per-GPU runner. `run.sh` selects the binary from the set name. |
| `harness/nvml.py` | An NVML dump and an instant-power sampler. |
| `analysis/` | One script for each experiment. `lmdata.py` holds the data loader and the job number of each set. |
| `results/` | The output of each script on the study data, with the question, the control and the result. |
| `plans/` | The plans of the cross-domain test and the GEMV reuse sweep, written before the runs. |

## Build and run

1. Install the Python packages for the analysis (`requirements.txt`).
2. Build the kernels and write the configs:

   ```
   make && make cfg
   ```

3. Submit one or more config sets from the top directory of the repository.
   The sets `dom*`, `cd*`, `qo`, `qk`, `qcs`, `qn`, `qg*`, `qr*` and `rep` have configs for 8 GPUs; all other sets have configs for 4.
   Ask for at most that many GPUs: a GPU without a config file stops with `missing cfg/<set>_r<rank>.txt`.
   Set the time limit from the run times: the sets of the doc figures (`t2 l1 wa gv2_smoke gv10 gv10u k`) take about 40 min in one job,
   the `qg*` sets about 25 min (results files give the time of each set). For example:

   ```
   mkdir -p logs
   LM_DATA=/scratch/$USER/b200pl/data PY=<python with pynvml> \
     sbatch -p main --time=30:00 --gres=gpu:4 -o logs/%j.out harness/job.sh l1 wa
   ```

4. If a GPU in the node is defective, set `SKIP_BUS=<pci bus id>`.
   On a board that is not in the clock-domain table of `kernel/common.cuh` (any GPU outside cayenne), the burst and schedule kernels stop.
   Run set `dom2` on the board first (`analysis/clock_domains.py`), then set `LM_DOMS=A` or `LM_DOMS=B` to the variant that it finds
   (see Clock domains below). Without Slurm, run `harness/job.sh` with `SLURM_JOB_ID=<tag>` and `SLURM_SUBMIT_DIR=<repository root>`.
5. Do the analysis. Each script reads the job number of each set from `lmdata.py`. For your own jobs, set `JOB_<SET>` for each set
   that the script reads (table below). A set can have a comma-separated list of jobs (for example `JOB_GV10=25717,25718`); the loader
   pools their rows. If no file of a set is found, the loader writes a warning.
   Two scripts also read a result file of another script: `doc_figs.py` (`MMA_PER_CYCLE_MD=<output of mma_per_cycle_by_sm_count.py>`)
   and `doc_figs_colocation.py` (`SCHEDULE_GEMV_MD=<output of schedule_gemv.py>`). Without these variables they read the files in `results/`.
   The figure scripts write over the figures in `results/fig/`. To keep the reference figures, run them in a copy of the repository.
   The steps for each number of the doc are in `results/doc_figs.md`.

   ```
   cd analysis && LM_DATA=/scratch/$USER/b200pl/data JOB_P1=<id> JOB_L1=<id> JOB_WA=<id> JOB_E1S=<id> python limits_single_burst.py
   ```

   | Script | Sets (`JOB_<SET>`) |
   |---|---|
   | `limits_single_burst.py` | p1, l1, wa, e1s |
   | `thresholds_by_sm_count.py`, `domain_clock_spread.py` | l1, wa |
   | `mma_per_cycle_check.py` | l1, wa, e1s |
   | `heavy_after_burst.py` | p2, l3, wb |
   | `light_after_burst.py` | p1, l3, wb |
   | `short_bursts.py` | t2 |
   | `light_work_vs_clock.py` | s3 |
   | `mma_per_cycle_by_sm_count.py` | k |
   | `duty_cycle.py` | p3 |
   | `hbm_clock.py` | hm |
   | `probe_overhead.py` | rul |
   | `probe_modes.py` | g0 |
   | `schedule_fixed_quota.py` | q4 |
   | `schedule_shared_pools.py` | qd, qt |
   | `schedule_light_corunner.py` | qo, qk, qn |
   | `schedule_gemv.py` | qgs, qgabA, qgabB, qgo, qgy, qgk, qgt |
   | `schedule_reuse.py` | qrs, qrk, qrt |
   | `clock_domains.py` | dom2 (`JOB_DOM`) |
   | `cross_domain_throttle.py` | cdx |
   | `ridge*.py` | the ridge and below-ridge sets (see `results/ridge_one.md` and `results/ridge_below.md`) |
   | `blog_figs.py` | t2, s3, l1, wa, q4, qt, ridge_one_a/b, bxmp_one_a/b |
   | `doc_figs.py` | t2, l1, wa, gv2_smoke, gv10, gv10u (and the table of `results/mma_per_cycle_by_sm_count.md`) |
   | `doc_figs_colocation.py` | qgk (and the tables of `results/schedule_gemv.md`) |
   | `gemv_after_burst.py` | gv2_smoke, gv10, gv10u, gv10v |
   | `gemv_smoke.py` | gv_smoke or gv2_smoke (`JOB_GV`, `GV_SET`), and the A/B files `abA*`, `abB*` of the same job |

The data (about 4 GB with the clock traces) is not in this repository.
Before each launch of the burst kernel, the GPU is idle for 2 s. If 0x4 is set before the launch starts, the analysis does not use that launch.

## Questions

1. Which limits decrease the SM clock during a burst of heavy work?
2. How much slower is heavy work and light work that starts after a burst?
3. At which power and SM count does each limit start?
4. Is the speed at the ridge point farther below its theoretical maximum than the speed at other arithmetic intensities?
5. Do all SMs share one clock? If not, which groups of SMs share a clock, and does the power cap act on each group or on the full chip?
6. Can a different schedule of the same work run faster under the cap?

## Experiments

| Script | Question | Experiment |
|---|---|---|
| `limits_single_burst.py` | 1 | The three limits on one burst (start dip, fast plateau, sustained steps), and a check for a fourth limit up to 2.5 s. |
| `thresholds_by_sm_count.py` | 1, 3 | The burst power for each SM count, and the limits that act at each SM count. |
| `heavy_after_burst.py` | 2 | The speed of heavy work after a burst, as a function of the gap and the work in the gap. |
| `light_after_burst.py` | 2 | The speed of light work (FFMA, DRAM-bound copy) after a burst. |
| `short_bursts.py` | 1, 2 | The clock after bursts of 20-100 ms, FFMA after a burst, and ten 30 ms bursts with idle gaps. |
| `light_work_vs_clock.py` | 2 | Six kinds of light work after a burst, against the clock ratio. |
| `gemv_after_burst.py` | 2 | GEMV in HBM (8 GB) and in L2 (32 MB) after a 100 ms burst, in 10 ms windows, and from idle. Figures in `results/fig/gemv/` (`results/gemv_after_burst.md`). |
| `gemv_smoke.py` | 2 | GEMV light work (V: 8 GB W in HBM, W: 32 MB W in L2) after a burst, and the MMA-loop A/B check of the GEMV commit (`results/gemv_smoke.md`). |
| `mma_per_cycle_by_sm_count.py` | 1 | MMA work per SM per clock cycle in each window, for each SM count. |
| `mma_per_cycle_check.py` | 1 | A check that MMA work per SM per cycle is constant, so MMA speed follows the clock. |
| `domain_clock_spread.py` | 5 | The clock spread over the 8 domains during a burst. |
| `ridge.py`, `ridge_figs.py` | 4 | Speed, SM clock and power against the arithmetic intensity, and the loop arms of the ridge kernel (`results/ridge.md`). |
| `ridge_one.py` | 4 | All ridge values of the blog from one job (`results/ridge_one.md`). |
| `ridge_below*.py` | 4 | Why the ridge kernel is slower than the roofline below the ridge: the single producer thread (`results/ridge_below.md`). |
| `clock_domains.py` | 5 | The 8 clock domains, measured with MMA on one SM at a time (`kernel/clock_domains.cu`). |
| `cross_domain_throttle.py`, `cross_domain_checks.py` | 5 | MMA on whole domains: the map with a second kernel, and whether the cap also slows the domains without MMA. |
| `schedule_fixed_quota.py` | 6 | Schedules with fixed work per SM: idle gaps and copy between MMA chunks. |
| `schedule_shared_pools.py` | 6 | Schedules with shared work pools and SM splits, with copy as the light work. |
| `schedule_light_corunner.py` | 6 | The order of light work after a burst, and SM splits with an FFMA or pointer-chase co-runner. |
| `schedule_gemv.py` | 6 | GEMV as the light work (Y: 8 GB W in HBM, Z: 32 MB W in L2): order after a burst, SM splits next to MMA, time-chunking, and the A/B check of the MMA loop (`results/schedule_gemv.md`). |
| `schedule_reuse.py` | 6 | SM splits and chunking with a GEMV that reads each 32 MB window k times, from the HBM GEMV (k = 1) to the L2 GEMV (`results/schedule_reuse.md`, plan `plans/gemv_reuse_sweep.md`). |
| `probe_overhead.py`, `probe_modes.py` | - | The effect of the clock-probe warp on the results. |
| `replication_*.md` (results only) | 1, 2 | Reruns of the SM-count and after-burst sets on more boards. |
| `duty_cycle.py` | - | The cost of the same 10 % duty cycle at four burst lengths. |
| `hbm_clock.py` | - | The HBM clock under the cap. It does not change. |
| `blog_figs.py` | all | The figures of the blog (`results/fig/blog/`) and the numbers that the blog takes from them (`results/blog_figs.md`). |
| `doc_figs.py`, `doc_figs_colocation.py` | 1, 2, 6 | The figures of the doc (`results/fig/doc/`) and a map of each doc number to its script (`results/doc_figs.md`). |
| `smoke_check.py`, `qz_check.py` | - | Smoke checks of new kernel features before a full job. |

## Clock domains (question 5)

- The 148 SMs are in 8 clock domains of 12 to 20 SMs. MMA on one SM decreases the clock of every SM in its domain (to about 1845 MHz) and of no other SM (about 1965 MHz).
- The map has two variants: boards `9D`, `C3` (A) and `1B`, `52`, `61`, `D1`, `DF` (B). They are different only in SMs 144-147. `kernel/common.cuh` selects the map from the PCI bus.
- The node has 8 B200s. The GPU on PCI bus 43 (`00000000:43:00.0`) is broken (all jobs set `SKIP_BUS=00000000:43`), so it has no map. Other boards can have a different map. `common.cuh` stops on an unknown bus, unless `LM_DOMS=A|B` selects a table (set it only after a `dom2` run on that board).
- Results: `results/clock_domains.md` (one SM at a time, job 24646, all 7 boards) and `results/cross_domain_throttle.md` (whole domains, job 24792). Plan: `plans/cross_domain_throttle.md`.
- `data/clock_domains/README.md` tells how to make the data with the harness (sets `dom2`, `domx`, `cdx`) and how to run the three scripts.
