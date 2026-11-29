# Data movement between the domains of one B200: topology, latency, energy per byte, cost to MMA under the cap (sets mvc, mve, mvb)

Questions (plan: `plans/data_movement_energy.md`):
- Q1: For each path between two domains, what are the latency, the bandwidth and the energy per byte?
- Q3: When the path runs at the same time as MMA and the cap acts, how much MMA speed does it cost?
- Q4: Does it matter if the path crosses the die (NV-HBI) or the GPC?

Kernel: `kernel/movers.cu`. It has one CTA per SM. Warp 0 runs MMA (the loop of `burst.cu`), warp 1 is a clock probe, and warps 2-7 are the movers.
Before each set it finds the die of each 4 KB chunk of its 4 GB buffer and of each SM, by latency, in the same process.
Jobs: 26107 (mvc: 7 boards, 2 rounds), 26108 (mve, mvb, bmvref: 7 boards, 2 rounds), 26113 (round 2, set mvd + bmvref: 5 boards, 2 rounds). Smoke jobs: 26106, 26112.
Tables: `results/data_movement_tables.md`. Script: `LM_DATA=<dir> python analysis/data_movement.py`.
T4 (no GPU): `results/start_dip_by_die_tables.md`, script `analysis/start_dip_by_die.py`.
Values are median [min, max] over the 7 boards.

## Answer

1. **The die of a clock domain is different on each board.** SM IDs are the same on all boards, but the map from IDs to dies is not.
   - 4 boards (1B, 52, D1, DF): die X = D0, D1, D3, D4 (70 SMs). This matches the B300 locality-domain map of arXiv 2611.07535.
   - Board 61: die X = D0, D5, D6, D7 (72 SMs).
   - The variant-A boards (9D, C3): die X = D0, D4, D6, D7 (74 SMs).
   - These are the three SM splits that arXiv 2609.24270 reports (70/78, 72/76, 74/74).
   - All clusters of 2-16 CTAs stay on one die (all boards, 3 launches each).
   - Thus a fixed map of SMs to dies is not correct. Use the topology row of the board.
2. **Latency.** Each value is ns per load for one SM with no load on the GPU. Near / far is the same die / the other die.
   - HBM, cold: 310 / 500 ns.
   - L2, warm, for sets of 64 KB to 48 MB: 148 / 151 ns. Above 48 MB, far data loses L2 capacity first: at 64 MB, near 252 / far 359 ns; at 96 MB, near 319 / far 504 ns.
   - Thus a warm far line is read at the near speed. This agrees with a copy of remote lines in the local L2, but this run does not prove it (A3 is open).
   - Under load (147 SMs at full HBM rate): near probe 324 to 394 ns, far probe 510 to 649 ns. The far probe is slowest when the background also crosses the die.
3. **Energy per byte.** Slope of board power against bytes moved, 5 rates, fill urand. With zero data, all wire paths cost 25-40 % less.

   | path | near pJ/B | far pJ/B (far - near) | max rate near / far, TB/s |
   |---|---|---|---|
   | HBM load, `ld.global` | 86 | 108 (+24) | 6.35 / 4.88 |
   | HBM load, TMA 1D bulk | 68 | 102 (+30) | 8.73 / 6.15 |
   | HBM store, `st.global` | 62 | 111 (+48) | 8.49 / 5.16 |
   | HBM store, TMA bulk | 63 | 108 (+45) | 7.40 / 5.01 |
   | L2 load (8 MB set), `ld.global` | 25.4 | 25.2 (0) | 11.8 / 11.7 |
   | `ld.shared` | 6.1 | | 33.9 |
   | `tcgen05.cp` (SMEM to TMEM) | 3.8 | | 18.6 |
   | `tcgen05.ld` (TMEM to registers) | 1.4 | | 61.7 |

   - A cross-die store costs about 75 % more than a near store. A cross-die load costs 28 % (ld) to 44 % (TMA) more.
   - The `cudaMalloc` order ("mix", half the chunks on each die) costs +17 (ld) and +28 (TMA) pJ/B over near.
4. **Under the cap, mover watts take MMA speed at one rate for all paths.**
   - Layout: MMA on 112 SMs and movers on the other 36 SMs (split).
   - MMA loss = 0.066 % per watt of mover power, R^2 0.96, n = 168. Mover watts = pJ/B from item 3 x GB/s.
   - Examples at full rate:

     | path | rate | MMA loss | predicted |
     |---|---|---|---|
     | TMA HBM load, far | 2.2 TB/s | 15.5 % | 14.9 % |
     | TMA HBM load, near | 2.4 TB/s | 11.1 % | 10.7 % |
     | L2 load | 2.6 TB/s | 4.3 % | 4.2 % |
     | `ld.shared` | 7.2 TB/s | 2.7 % | 2.9 % |
     | `tcgen05.ld` | 13 TB/s | 1.5 % | 1.2 % |
   - With zero-data MMA, all split rows run at rate 1.000 (no cap). Thus all of this loss is the cap.
   - The only misses: TMA at 25 % duty loses about 1.5 points more than predicted. The TMA rows have a fixed cost of about 50 W at low rate (intercept 250 W against 202 W idle).
5. **Cross-die data costs MMA per byte, not per watt.**
   - Arm: movers on die X only, MMA on all 148 SMs.
   - Near and far give the same MMA rate (0.86) and the same clock (1341 / 1334 MHz) at about the same mover watts.
   - But the far arm moved 2.32 TB/s against 3.89 TB/s near. Thus each far byte costs 1.67 x the MMA time of a near byte.
6. **Movers in the same CTA as the MMA also cost issue slots (same layout).** With zero-data MMA and no cap (0x4 share 0), the MMA rate falls to:
   - `ld.global` HBM at 25 % duty: 0.938.
   - L2 load at full rate: 0.916.
   - `ld.shared`: 0.967.
   - `tcgen05.cp`: 0.34. This is the tensor pipe (structural), not power: board power was 373 W.

   TMA load and store, and `tcgen05.ld`, cost no issue slots (zero rate 1.000). At full HBM rate the zero-data rows also reach the cap, so the cap part cannot be found in this layout.
7. **The start dip is per die (T4, old data from cdx job 24792, die map from item 1).**
   - In the first 0.3 ms of an MMA burst, a light domain loses 257 [253, 270] MHz per 100 MMA SMs on its own die.
   - From MMA SMs on the other die it loses only -14 [-22, 6] MHz per 100 (R^2 0.95, 84 points, 7 boards).
   - In arm B0 (MMA on D0 only), the light domains on the other die have a dip of exactly 0.
   - The sustained cut (400-1200 ms) stays chip-wide, as in `results/cross_domain_throttle.md`.
   - This explains the different L2b dip on the A and B boards: on the B boards, both light domains of L2b are on die Y with fewer MMA SMs.
8. **Bandwidth against SM count (B).**
   - Up to 35 SMs on one die, the rate scales linearly. One SM reads about 55 GB/s near and 40 GB/s far (`ld.global`), or 85 / 76 GB/s (TMA).
   - Die X and die Y give the same per-SM rate.
   - One die alone reads at most about 4-4.8 TB/s near and 2.5-3.3 TB/s far. Both dies together read 6.3 TB/s (ld) or 8.3 TB/s (TMA).
9. **The MMA loop of movers.cu is the loop of burst.cu.** A/B with build/burst (bmvref) gives a ratio of TFLOP/s per MHz per SM of 1.000 [0.998, 1.001] (urand) on 7 boards.

## Round 2 (job 26113, 5 boards; tables in the second part of `results/data_movement_tables.md`)

10. **DSMEM costs as much as L2: 26 pJ/B.** That is 4 x more than `ld.shared` in the same SM (6.1 pJ/B), and the cost is the same for clusters of 2, 4, 8 and 16.
    - The rate falls as the cluster grows: 4.72 TB/s (cl 2, 148 CTAs) down to 3.50 TB/s (cl 16, 112 CTAs).
    - Next to MMA in the same CTA, DSMEM also takes SMEM port time: the zero-data rate is 0.932 with no cap.
11. **Multicast saves energy for each byte that lands in SMEM.**
    - TMA load from HBM: 62 pJ/B with cl 2 launch, no multicast.
    - Multicast to 2 CTAs: 44 pJ/B per byte landed. Multicast to 4 CTAs: 27 pJ/B per byte landed.
    - Thus each extra destination costs about 20-25 pJ/B, close to the DSMEM cost.
    - Next to MMA: multicast cl 2 at 4.1 TB/s landed costs 9.4 % of the MMA rate. Plain TMA at 3.1 TB/s costs 11.8 %.
12. **Remote lines are copied into the local L2 (A3), and all SMs of the die share the copy.**
    - First touch from die X of a far line that is warm in die Y's L2 costs 336 ns, that is 2.3 x a local hit. The second pass costs 150 ns.
    - A far line read before by another SM of die X (another clock domain) costs 150 ns at the first touch.
    - Near lines warmed by die Y are local hits (147 ns). Thus a line has its home in the L2 of its own die.
13. **PCIe is on die Y on every board.**
    - Host-memory latency: 958 ns from die Y, 1103 ns from die X.
    - Zero-copy reads: 51.5 GB/s from either die. Copy engine: 55 GB/s in each direction.
    - Board power stays within about 10 W of idle in all PCIe rows (so energy is at most about 200 pJ/B).
    - Under full zero-copy load, a single host read takes 34-37 us (queueing).
    - Host loads on 36 SMs cost the MMA 0.3 %.
14. **F: the start dip is local to the die, and it is not the cap.**
    - MMA on the 70 SMs of die X only (no cap: 0 MHz at 400-950 ms): die X -205 MHz at 0-0.1 ms, die Y +3 [-3, 4] MHz.
    - The same 70 SMs spread over both dies: both dies -135 / -141 MHz.
    - With MMA on all SMs, both dies dip the same and then the cap (chip-wide) takes over from about 10 ms.
15. **D: the clock each path follows** (split rows, mover SMs at the cap clock against no cap, full rate on 36 SMs):
    - TMA HBM, L2, `ld.shared` and `tcgen05` paths follow the SM clock: s 0.87-1.0.
    - `ld.global` HBM follows it only in part: s 0.60-0.66, latency-bound, as the pointer chase in `results/hbm_clock.md`.
    - On 36 SMs no path saturates HBM. The full-chip copy (s 0.18, `results/hbm_clock.md`) is the saturated case.
16. Cluster launch alone does not change the MMA rate (ratio 1.000). The MMA loop A/B against build/burst after the round-2 code change is 1.001 [0.997, 1.002].

## Production meaning

- Placement matters most for stores and for the producers of an MMA kernel.
  - A kernel that loads its tiles with TMA over the `cudaMalloc` order pays about 28 pJ/B more than a die-local one.
  - At about 5 TB/s that is about 140 W. Under the cap this is about 9 % of the MMA rate (item 4).
- Data in L2, SMEM or TMEM is cheap. Each step closer to the tensor core cuts the cost per byte by about 4 x (25, 6, 1.4 pJ/B).
- MMA kernels should use TMA, not `ld.global`, for their tiles (item 6).
- When several CTAs need the same tile, multicast is cheaper than separate loads, and also cheaper than DSMEM after a local load (items 10, 11).
- A burst on one die does not slow the other die in the first milliseconds (item 14). Light work placed on the other die keeps its clock until the cap acts.

## Caveats

- **What pJ/B includes.** Each value is board-level and includes the SM-side issue cost of the mover. The near/far difference is the cleaner number for the NV-HBI.
- **Die classification.** Chunks are kept only when both latency passes agree (88 % of the buffer). The arms with only near or only far data use those chunks.
  The address granule test (512 B probes) puts 23-37 of 4096 chunks on both dies. This is in the range of probe noise.
- **Dies are named per board.** Die X is the die of SM 0's domain D0 on that board. Which physical die that is can differ between boards.
- **PCIe energy is only an upper bound.** The rate is fixed at the link limit (51-55 GB/s), and the power change (about 6-10 W) is near the noise of the counter.
- **NVML counter.** The counter can read 3-5 % high (`results/ridge.md`). The slopes use the same counter for every rate, so the bias mostly cancels.
