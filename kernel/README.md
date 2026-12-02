# Experiment setup

This file tells how the kernels make their load, where the clock probe is, and how we get the numbers.

| Kernel | Binary | Config sets | Use |
|---|---|---|---|
| `burst.cu` | `build/burst` | all sets that are not listed below | Timed phases of MMA bursts, gaps and light work, with the clock probe. |
| `schedule.cu` | `build/schedule` | `q*` | Fixed work: a phase ends when the SM completes its quota. |
| `clock_domains.cu` | `build/clock_domains` | `dom*` | MMA on one SM, clock of each SM (the clock-domain map). |
| `ridge/ridge.cu` | `build/ridge/ridge` | `ridge_*`, `below_*` | The ridge-point kernel (question 4). |
| `ridge/producer_variants.cu` and copies | `build/ridge/<name>` | `belowb*`, `bx*` | Study kernels for the work below the ridge (`results/ridge_below.md`). |

`common.cuh` holds the host code of `burst.cu` and `schedule.cu`. `ridge/host.cuh` holds the host code of the ridge kernels. `ptx.cuh` holds the PTX wrappers of all kernels.

## One launch, one schedule

- One trial is one persistent launch of `burst.cu`. The launch has one CTA for each SM: 256 threads and 200 KB of shared memory.
- A green context gives the launch n SMs (`cuDevSmResourceSplitByCount`). The driver can change n to the nearest SM count that it supports.
- The config line gives a schedule of phases, for example `pat=G50,H500,G500`: 50 ms gap, 500 ms burst, 500 ms gap.
- All CTAs start at one globaltimer value t0. Each warp compares globaltimer with the end of its phase, and then goes to the next phase.
- The host records the error at each phase edge (`ph_edge0_us`, `ph_edge1_us`) in the output.

## Heavy work: the MMA loop

- Warp 0 of each CTA issues the MMA. It fills one A tile and one B tile in shared memory with random data (`urand`) or zero data (`zero`) before t0.
- In a burst, warp 0 issues batches of 64 bf16 `tcgen05` MMA (M128 N256 K16). The accumulator is in TMEM. Two batch commits are in flight at the same time.
- The loop uses the same tiles again and again. Thus a burst has no global memory traffic, and the tensor cores supply almost all of the load.
- Each CTA counts its batches in each phase, and in the first 2 ms of each phase. Batches per ms give the MMA speed.
- Medium MMA (`M` phases) is the same loop on `mk` SMs only. The host puts these SMs in all 8 clock domains.
  With `mdom=<d>.<d>...` (set `cdx`), the MMA SMs are all the SMs of the listed clock domains. `mdom` needs `n=148` and cannot be used with `mk`.

## Light work

- Warps 2-7 of each CTA do the light work. The letter of the phase sets the kind:
  - `F`: FFMA with 4 independent chains for each lane.
  - `C`: copy between two 8 GB buffers with `ld.global.cg` and `st.global.cs`. ncu shows that the copy is DRAM-bound for its first 50 ms.
  - `S`: `ld.shared.v4` reads from 64 KB of shared memory.
  - `T`: `tcgen05.ld` reads from tensor memory.
  - `L`: `ld.global.cg` reads from a 32 MB set that stays in L2.
  - `P`: a pointer chase. One dependent HBM chain for each warp, over 2 GB.
  - `V`: GEMV on a bf16 W of 8 GB (the copy source buffer, so HBM-resident and memory-bound). A warp step is one row of W (4096 bf16 = 8 KB): 16 `ld.global.cg.v4` loads, FMA with x (4096 bf16 in shared memory, loaded once), fp32 accumulate, shuffle reduce. The row sums go to a sink. Units are bytes of W read.
  - `W`: the same GEMV on the first 32 MB of W, which stays in L2. Units are bytes of W read.
  - `Y`, `Z`: the same GEMV (Y: 8 GB W, Z: 32 MB W) fed by a TMA ring, as in `kernel/ridge`. Lane 0 of warps 2 and 3 (two producers,
    see `results/ridge_below.md`) issue 16 KB `cp.async.bulk` loads (2 rows) into 8 slots at smem 64-192 KB; warps 4-7 take the rows
    (x in registers, fp32 FMA, shuffle reduce). Each CTA owns 1/n of W and walks it in order, so no CTA reads the rows of another
    (`results/gemv_smoke.md`: with one global order the CTAs drift into L2-sharing convoys after 100-300 ms). Y reads at the HBM read rate.
  - `U`: the loop of V, but CTA b owns 1/n of W (as in Y), and its 6 light warps walk its rows in turn. Thus no CTA reads the rows of
    another, and no read hits in L2. U is the "old" HBM GEMV of `results/gemv_after_burst.md`: about 4.3-4.6 TB/s, not memory-bound.
  - x of V/W/Y/Z/U is at smem 48-56 KB (above the MMA tiles; it was at 128 KB before the TMA ring).
  - W is random nonzero bf16 (|v| in [0.5,1)), filled on the device at setup, and it does not depend on `data=`. `data=` sets only the MMA tiles.
- Each warp counts its work units. Units per ms give the light-work speed.
- `hr=none` stops the FFMA chain of the clock probe on all SMs, also on the tracer SMs. The probe still records the clock.

## The clock probe

- Warp 1 of each CTA is the clock probe (`ruler` in the code). It does a chain of dependent FFMA, or it sleeps.
- At intervals of 50 us, it writes globaltimer, `clock64`, and its FFMA count to a buffer in global memory.
- The probe reads two counters at the same time to get the SM clock.
  It divides the change in `clock64` by the change in globaltimer for the same interval.
  - `clock64` counts the cycles of this SM. Its rate changes when the SM clock changes.
  - globaltimer counts nanoseconds for the full GPU. Its rate does not change. It is also the time base for the schedule, the bins, and the NVML samples.
  - Example: 77,050 cycles in 50,000 ns gives 1541 MHz.
- The FFMA count gives the speed of a small latency-bound task.
- The probe is in the same CTA as the MMA warp because of these reasons:
  - It measures the clock of the SM that does the MMA.
  - It does not use an SM of the burst, and it does not use the tensor cores.
  - A probe in a different CTA or kernel must share an SM with the burst or use one of its SMs. That changes the load.
- In gaps, the config key `gap` sets where the probe runs: `dense` (all SMs), `sparse` (one tracer SM in each clock domain), or `quiet` (no SM).
- `probe_overhead.py` compares the probe on all SMs with the probe on the 8 tracer SMs only. The MMA speed changes by less than 0.5 %.

## Timing and reports

A kernel cannot send data to the host during the launch.
Thus each probe writes its records to a buffer for its SM in global memory (`ring` in the code), and the host reads the buffers after the launch.
The buffer has space for 1.2 times the number of records in the launch, plus 1000, with a maximum of 240,000 records (12 s).
The probe stops when its buffer is full and does not write over earlier records.
The record times are different on each SM, thus the host puts each interval in a 0.1 ms bin by its globaltimer value.

- Before each launch, the GPU is idle for 2 s (`reset_s`). If NVML shows 0x4 in the last 100 ms of the idle time, the analysis does not use the launch.
- A host thread reads NVML at 1 ms intervals: clock, power, temperature, and clocks-event reasons. The NVML energy counter gives the mean power of the launch.
- For each 0.1 ms bin, the host keeps the median over the SMs of each clock domain and over all SMs.
- A clock domain is a group of SMs with one clock. MMA on one SM decreased the clock of only 12 to 20 SMs, from 1963-1965 MHz to 1839-1853 MHz.
- `clock_domains.cu` (config set `dom2`, `analysis/clock_domains.py`) finds the domains. Each launch runs MMA on one SM, and the probe on each other SM measures its clock.
  An SM is in the domain if its clock is less than 97 % of the fastest SM. The runs on 7 GPUs found 8 domains in two map variants, which are the `DOMS_A` and `DOMS_B` tables in `common.cuh`.
- The host writes one trace file for each launch: `float32 [9 series][2 values][bins]`. The values are the SM clock (MHz) and the probe FFMA rate.
- The host writes one JSON row for each launch: the config, the phase times, the batch and work counts, the energy-counter power, and the NVML samples.
- The analysis uses windows in ms after a phase starts. For each GPU, it calculates the median over all launches of one config. Each table cell shows the median over GPUs, with [min, max].
- Each `urand` launch has a `zero` launch as its control. The analysis divides each speed after a burst by the speed of the same work after 2 s of idle on the same GPU.

## Clock-domain map for each board

- The boards do not all have the same map (job 24646, `results/clock_domains.md`). `common.cuh` has two tables:
  - `DOMS_A`: boards `9D`, `C3`. D0 has SMs 142-147.
  - `DOMS_B`: boards `1B`, `52`, `61`, `D1`, `DF`. SMs 144 and 145 are in D3, and SMs 146 and 147 are in D4.
- `init_dev()` selects the table from the PCI bus. If the bus is not in the list, the program stops with an error.
  For a board that is not in the list, `LM_DOMS=A|B` selects the table (host code only). Set it only after a `dom2` run on that board.
- The list has 7 of the 8 GPUs of the node. The GPU on PCI bus 43 is broken and has no map.
- The JSON row records `dom_variant` and the full map (`doms`).
- Jobs before set `cdx` used `DOMS_A` on all boards. On variant B boards, do not compare the domain series of new jobs with old jobs.

## Schedule kernel (`schedule.cu`)

This kernel is for question 6 (`results/schedule_*.md`). It has the same MMA loop, copy loop and clock probe as `burst.cu`.

- A phase ends when the SM completes its work quota, not at a time edge. Thus two schedules of the same work can be compared by total time and energy.
- Each SM goes through the phase list on its own. The output row gives the time of the last SM, the energy, and for each phase the median time, the work and the median clock.
- Phase tokens: `Hq<batches>` (MMA), `Cq<MB>` (copy), `Fq<units>` (FFMA), `Pq<hops>` (pointer chase), `Yq<MB>` / `Zq<MB>` (GEMV, MB of W per SM), `G<ms>` (idle).
- `Hp`, `Cp`, `Fp`, `Pp`, `Yp` and `Zp` take work from a shared pool (`pool=<H>:<C MB>:<F>:<P>:<Y MB>:<Z MB>`) until the pool is empty.
- Reuse (`rk=<k> rw=<MB>`, Y kinds only): W is read as windows of `rw` MB (default 32), each window `rk` times, then the next window. k = 1 is a stream like Y, large k is L2-resident like Z. Without `rk`, Y is unchanged. In quota mode each CTA reads its own slice of each window, and its position goes on across phases. The producer computes the window address once per grab (pool) or in 32 bits (quota): 64-bit divisions for each tile limited the rate to about 57 GB/s per SM. Results: results/schedule_reuse.md.
- Y and Z are the TMA-fed GEMV of `burst.cu` (Y: 8 GB W in HBM, Z: 32 MB W in L2), in a function that is not inlined, so the MMA loop code
  does not change (SASS diff against main: same instructions; A/B in `results/schedule_gemv.md`). With a quota, CTA b reads its own 1/148 of W
  and each producer issues half of the tiles. With a pool, the producers take runs of 16 tiles (256 KB) from a global counter.
  One SM reads at most about 79 GB/s of W (ring and FMA limit). Thus Y is memory-bound only on about 96 SMs or more, and Z reads about
  11.5-11.8 TB/s on 148 SMs (burst.cu Z: 12.3-12.6 TB/s).
- With `nh=<n>` and `patb=`, blocks 0 to n-1 run `pat` and the other blocks run `patb`. This gives an SM split at the exact count n.
- The pooled copy (each warp copies its own block) is about 30 % slower than the copy of the quota phases. Compare each schedule only with the sequential schedule of the same test.

## Ridge-point kernel (`ridge/ridge.cu`)

This kernel is for question 4 only (`results/ridge.md`). It is not `burst.cu`, and it has no phases and no tracer SMs.

- One persistent CTA for each SM (224 KB of shared memory) and 2 warps. The launch has one CTA for each SM of the GPU
  (148); the shared memory allows only one CTA on an SM. With n < 148 (config `n=`), the CTAs with an index of n or
  more exit at once, so n SMs do the work. The block scheduler, not the kernel, selects which SMs these are.
- Thread 0 (the producer) loads 16 KB A tiles from HBM into a ring of 12 slots with TMA. Each CTA reads its own part of a 4 GB buffer, so L2 does not supply the data again.
- Warp 1 (the MMA warp) waits for a full slot. It then issues `tcgen05.mma` (M128 N256 K16, bf16) with the tile as A and a resident 32 KB B tile. One MMA is 128 cycles of tensor work.
- The mean number of MMAs for each tile is I / 64, where I is the tensor FLOP per HBM byte. I = 0 is TMA only. I = inf is MMA only, with no HBM loads.
- A 16 KB tile holds 4 K16 slices (128 B per row). With k MMAs for each tile, MMA j uses slice j % 4, so with k > 4 the
  MMAs use the same data again. The FLOP count is correct, but the kernel is not a GEMM: k sets how often each byte
  loaded from HBM is used. In this section k = MMAs per tile and n = the number of active SMs.
- Thread 1 (the probe) reads `clock64` and globaltimer at the edges of the measured window. This gives the SM clock of the row.
- The host reads the NVML energy counter at the same edges. This gives the board power.
- `noload=1` makes the producer give each slot without a TMA load. This measures the MMA loop alone.
- Arms change only the MMA-warp loop. `naive` is the base loop. `opt` adds three changes: K (a compile-time MMA count and unrolled slots), L (a non-blocking test of the next slot), C2 (one commit for each 2 tiles). The other arms are the single changes and their pairs.
- The kernel does not read the accumulators, so the numerical result is not checked.
- `ridge.cu` uses the shared `ptx.cuh`. Its host helpers are in `ridge/host.cuh`: the NVML sampler, the device init and the
  config parser from `common.cuh`, without the clock-domain map, so the kernel runs on any B200.
- The rate is sensitive to small changes in the MMA and producer loops. After a change to `ptx.cuh` or `ridge.cu`, compare
  the SASS of `ridge_kernel` (`cuobjdump -sass build/ridge/ridge`) with the SASS before the change.
- `ridge/producer_variants.cu` (`build/ridge/producer_variants`) is a copy of `ridge.cu` for `results/ridge_below.md`. It adds producer
  variants (`pv=`: the stop test once per 16 tiles, two 8 KB TMA boxes, a 1-D bulk copy, at most 6 / 3 / 1 loads in flight)
  and heater blocks (`h=`, `hdata=`: extra CTAs that run the MMA-only loop with no HBM loads, to lower the clock with the
  power cap). It builds only the arms naive and opt. `harness/run.sh` runs the `belowb*` sets with it.
- Four copies of `producer_variants.cu` are for phase C of `results/ridge_below.md`. Each adds one knob:

  | Kernel | Knobs | Config sets | Result |
  |---|---|---|---|
  | `ridge/ring_size.cu` | ring size `s=` | `bxring*` | `results/ridge_below_ring.md` |
  | `ridge/tile_timestamps.cu` | per-tile timestamps `ts=` | `bxts*` | `results/ridge_below_ts.md` |
  | `ridge/tma_box.cu` | box size `box=`, L2 prefetch `pf=`, multicast `mc=` | `bxbox*` | `results/ridge_below_box.md` |
  | `ridge/producer_threads.cu` | producer threads `np=`, CTAs per SM `cps=`, slots `ns=` | `bxmp*` | `results/ridge_below_mp.md` |

  `harness/run.sh` runs the A/B reference sets `bx*_ref*` with `build/ridge/producer_variants`. `make below` builds all of
  them. At their default settings their SASS must match `producer_variants.cu` (see each result file).
- `ridge/producer_threads.cu` with `np=2` is the fix of the blog (two producer threads, A4).
