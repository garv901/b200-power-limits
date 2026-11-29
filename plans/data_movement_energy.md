# Plan: data movement across the domains of the B200: latency, bandwidth, energy, and the power cap (draft)

Status: run 2026-11-29 (jobs 26106-26108), results in `results/data_movement.md`. Mega MoE is out of scope (user, 2026-11-29). Round 2 (job 26113) ran DSMEM, multicast, PCIe, A3, A4, D, F. Open: B3 (two flows on the NV-HBI), ncu fabric counters.

## 1. Questions

Q1. For each path between two domains of one B200 (section 3), what are the latency, the bandwidth and the energy per byte?
Q2. Which clock does each path run on (does it slow down when the cap cuts the SM clock)?
Q3. When the path runs at the same time as MMA and the cap acts, how much MMA speed does it cost?
Q4. Does the topology change Q1 to Q3: same die or cross die, same GPC or different GPC, same clock domain as the MMA or not?

## 2. What we know now

From this repo:
- The cap cut is the same in MHz on all 8 clock domains (`results/cross_domain_throttle.md`).
- An HBM copy co-runner takes the power and the MMA clock does not go up. An L2 GEMV co-runner gives the clock back
  (`results/schedule_light_corunner.md`, `results/schedule_reuse.md`). No pJ/B number exists for any path.
- The HBM clock stays at 3996 MHz under the cap (`results/hbm_clock.md`). Copy s = 0.18, pointer chase 0.61, FFMA 1.03.
- Existing movers: `burst.cu` kinds C, L, S, T, P, Y, Z; the TMA ring of `ridge.cu`; multicast and box size in `ridge/tma_box.cu`.

From the literature:
- arXiv 2611.07535v2 (B300, CUDA 13.4, driver 615.71): two locality domains (LD), one for each die.
  Same die / cross die (accessor on die 0): HBM chase 295 / 489 ns; L2 chase 136 / 139 ns; HBM stream read 3.63 / 2.65 TB/s;
  L2 write 3.70 / 2.44 TB/s. `cudaMalloc` stripes over both dies (5.2 TB/s on 70 SMs). Thus about half of the HBM bytes of a normal kernel cross the die boundary.
  Remote reads are possibly copied into the local L2; writes always cross (their hypothesis, not tested).
- arXiv 2609.24270 (B200): remote L2 latency about 2x local; the SM split between the two partitions is 70/78, 72/76 or 74/74.
- **The die map from 2611.07535 agrees with our clock-domain map.** Its LD0 = {0-3, 6-9, 16-19, ..., 142-147} is our D0 + D1 + D3 + D4,
  and its LD1 = {4-5, 10-15, ...} is D2 + D5 + D6 + D7. That is 70 / 78 SMs on both of our map variants.
  Hypothesis H0: one clock domain = one GPC, and die X = {D0, D1, D3, D4}, die Y = {D2, D5, D6, D7}. Phase T tests this on B200.

## 3. Gaps in 2611.07535 that this plan fills

| Gap in the paper | Why it matters | Where in this plan |
|---|---|---|
| No power, energy, clock or power cap data. Clocks not locked, recorded only in one study. | Their speedups can include a clock change. The energy cost of crossing the die is not known. | C (pJ/B same die vs cross die), D, E, F; every row records the clock |
| B300 only; B200 only for one driver test | Our boards are B200, 7 boards, 2 map variants | all; board spread in each table |
| No GPC-level data, no SM-to-GPC map | Clock domains are probably GPCs (H0) | T1, T2 |
| No TMA, SMEM, DSMEM, TMEM or cluster tests | Modern kernels move data with TMA and tcgen05, not `ld.global` | C, E arms with TMA load / store, multicast, DSMEM, `tcgen05.cp/ld` |
| Loaded latency not measured | Latency under load is what a producer sees | A2 |
| Remote L2 replication and write path: hypothesis only | Replication costs L2 capacity and possibly energy | A3, C (read twice, fabric counters) |
| Contention inferred, not shown by counters | | A2, B3 with `lts__t_sectors_srcunit_ltcfabric*` (single-metric ncu passes) |
| Streaming tests on 70 SMs (pinned) vs 148 (unbound): SM count and placement change together | | B: matched SM counts in each comparison |
| Die asymmetry (die 1 slower in collectives) not explained | Possibly the die that holds the PCIe / NVLink ports | A4: chase and stream from each die; H2D / D2H copy into memory on each die (PCIe only, no NVLink) |
| Thread counts and load instructions of the stream kernels not stated | Results cannot be reproduced | all kernels in the repo, SASS recorded |

## 4. Placement: how we put data and SMs on a die

- Memory. Option 1: the LD API (`CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN`, CUDA 13.4). Our toolkit is 13.1 (no match in `cuda.h`).
  Driver 620.70 is newer than the paper's 615.71, so a user-space 13.4 toolkit possibly works. Check this first (one `cuDriverGetVersion` and one LD allocation).
  Option 2 (fallback, and the check of option 1): the chunk-to-die bitmap from T3, and address lists of die-local chunks.
- SMs. 1 CTA per SM, the CTA reads `%smid` and does work only if its SM is in the wanted set (the `mdom` method of `burst.cu`).
  This gives exact SM sets. Green contexts give only counts (and allocate "normal" SMs first, 2609.24270).

## 5. Experiment groups

Common rules: 1 CTA per SM, the clock probe of `burst.cu` (warp 1, 50 us records), NVML 1 ms sampler and energy counter,
2 s idle before each launch, rounds in random order, at least 4 boards, urand / zero pairs where data can matter.
Claim rule: the same sign on all boards and more than the stated threshold.

### T: topology (1 GPU per board, about 5 min; run on all 7 boards)
- T1. SM to GPC: clusters of 8 to 16 with `cudaLaunchKernelEx`, record `%smid`. Compare with `DOMS_A` / `DOMS_B` (H0).
- T2. SM to die: HBM chase from one SM in each clock domain to 4096 chunks of a 2 GB buffer. Two latency tiers. Compare with H0.
- T3. Chunk to die bitmap, and the granule of the address hash. Output `cfg/topology_<bus>.json`.
- T4. Retro-check on old data, no GPU: in `cdx`, arm L2b (light domains D5, D6: both on die Y under H0) had a much smaller start-dip spill
  than L2a and L2c (one light domain on each die). Group the `cdx` start-dip data by die. If the dip spreads inside a die more than across dies, F tests it.

### A: latency
- A1. Unloaded chase for each source: SMEM, DSMEM (same TPC, same GPC), L2 near / far, HBM near / far. Working set 16 KB to 1 GB.
- A2. Loaded latency: the same chase while 0 to 100 % background traffic runs on the same link, and on the other die's link.
- A3. Remote L2 replication: read a cross-die 8 MB set two times. Second pass near or far latency? Fabric sectors on each pass. Also the usable L2 capacity for remote data.
- A4. Die asymmetry: A1 from die X and die Y. PCIe H2D / D2H with the copy engine into memory on each die.

### B: bandwidth scaling
- B1. For each path and engine (`ld.global`, TMA load, TMA store, multicast 1/2/4): rate against SM count 1 to 148, and against the number of GPCs (1 to 8) at a fixed SM count.
- B2. Same die vs cross die at matched SM counts (35 and 70 SMs on one die, reading its own die or the other die).
- B3. Two flows at the same time (die X to die Y and die Y to die X): is the NV-HBI shared? Fabric counters.

### C: energy per byte (below the cap)
- Fit board power `P = P0 + e x BW` over 5 rates (rate limiter in the mover). All rows: 0x4 share 0, SM clock at the idle value. 3.5 s rows, window 0.4-0.95.
- Paths: HBM to SMEM (TMA, near / far), SMEM to HBM (TMA store, near / far), L2 to SMEM (near / far), `ld.shared`, `tcgen05.cp`, `tcgen05.ld`,
  DSMEM (cluster 2 and 16), multicast 1/2/4, PCIe H2D. Data in the moved bytes: zero, urand, constant nonzero (data-fill result: switching sets MMA power; test if this holds for wires).
- Output: pJ/B and pJ/bit for each path. The cross-die cost = e(far) - e(near).
- Small paths: if a path cannot change the board power by about 20 W on 148 SMs, report an upper bound.

### D: which clock each path follows
- The cap is the lever (clocks cannot be locked, job 24856): each mover in 4 ms slices between H30 bursts, urand vs zero (method of `hbm_clock.md`).
- Output: s for each path. Expect `ld.shared` and `tcgen05` near 1; HBM near 0.2 (known). Unknown: L2 near vs far, NV-HBI, DSMEM.

### E: cost to MMA under the cap (main group)
- Layout E-same: MMA warp and mover warps in the same CTA on all 148 SMs. Layout E-split: MMA on 112 SMs, mover on 36.
- Mover rate 0, 25, 50, 75, 100 %. Each path from C. urand / zero pairs.
- Output: MMA % lost per TB/s for each path; the cap part as in `schedule_reuse.md`. Test: does C's pJ/B times the BW predict the MMA loss?
- Topology arms: mover on the same die as the data vs cross die (same bytes, same SMs); mover in the MMA clock domains vs in other domains (E-split with whole domains, the `mdom` method).

### F: transients
- From the probe trace of E: start dip and recovery (windows 0-0.3, 0.3-1, 1-2, 2-10, 10-40, 40-400, 400-1200 ms), with and without each mover.
- If T4 shows a per-die dip: MMA on all GPCs of die X only vs the same SM count over both dies, ruler on die Y.

## 6. Code

New kernel `kernel/movers.cu` (host from `common.cuh`), one CTA per SM, SM set from `%smid`:
movers `ldg`, `tma_ld`, `tma_st`, `tma_mc`, `lds`, `tc_cp`, `tc_ld`, `dsmem`; a rate limiter (`nanosleep` per tile, set from a target GB/s);
an address list (near / far chunks); the clock probe of `burst.cu`. The E group needs the MMA loop in the same CTA: reuse the H loop of `burst.cu` without changes,
and check its SASS against `burst.cu` (memory `ix-issue-loop-sensitive`). Chase and topology: `kernel/topo.cu`.

## 7. Risks

1. No NVLink in this plan (TP with urand took the node down twice; memory `ep-power-study`).
2. The 13.4 toolkit can fail on driver 620; then use only the T3 bitmap. If the hash granule is smaller than a TMA box, use `ld.global` for the cross-die arms.
3. NVML energy counter high mode (3-5 %, `results/ridge.md`). C uses many rows; check each row against `w_max_nvml`.
4. ncu replay restores memory and fakes DRAM reads (memory `rnn-real-workload`): single-metric passes, `--cache-control none`.
5. GPU on bus 43 is broken; smoke jobs on gpu:2 (memory `one-gpu-jobs-hit-bus43`).

## 8. Order and GPU budget (estimate, needs approval)

| Step | GPUs x time |
|---|---|
| LD API check (13.4 toolkit) + T | 1 x 15 min, then 7 x 10 min |
| T4 | no GPU |
| C + D | 1 x 10 min smoke, then 4 x 45 min |
| E (+ F from the same traces) | 4 x 45 min |
| A + B | 4 x 30 min |
