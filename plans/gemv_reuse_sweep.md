# GEMV reuse sweep and real-workload screen (plan, 2026-11-28)

Follows results/schedule_gemv.md. Two goals:
1. Measure how the schedule levers change as a GEMV goes from HBM (Y) to L2 (Z). One parameter: the reuse k = the number of
   passes over each window of W after it comes from HBM. k = 1 is Y, large k is Z.
2. A paper screen of real workloads. It places each one on the k axis before any profiling.

## Part 1: the reuse sweep

### Why k and not a separate prefetch phase
The first pass over a window reads it from HBM into L2. That pass is the prefetch, so no separate prefetch instruction is needed.
A fused phase (window w, k passes, next window) covers the "prefetch, then reuse" pattern with one new kind. A separate
`cp.async.bulk.prefetch.L2` phase is useful only if we later test a prefetch in the slot and its use much later (see "Not in this plan").

### Kernel (kernel/schedule.cu, branch gemv-sched)
- New kinds `Rq<MB>` (quota) and `Rp` (pool, a 7th `pool=` field in MB). Both reuse the TMA ring of `gemv_phase`.
  Only the producer's tile index changes.
- New row keys `rk=<k>` (passes per window) and `rw=<MB>` (window size, default 32). They go to `gemv_phase` by value (the
  __grid_constant__ trap).
- Tile index:
  - Pool mode: stream index s (the global grab counter), Lt = rw / 16 KB.
    tile = ((s / (Lt * rk)) * Lt + s % Lt) mod (8 GB / 16 KB).
    All SMs walk the same window together. The 8 GB buffer means a new window is never already in L2.
  - Quota mode: each CTA reads its own slice of each window, Ls = Lt / 148. A CTA moves to the next window after rk passes
    over its slice.
- Checks before any data is trusted (memory: ix-issue-loop-sensitive):
  - a SASS diff of the MMA loop (scratchpad `ab/mmadiff.sh`; rebuild it if /tmp was cleaned);
  - an A/B job against build/schedule (qgk rows Ap-Y and S96-Z): all medians within 0.5 %;
  - compute-sanitizer on one short row.

### Sets (harness/configs.py; hr=none, urand/zero pairs, the same claim rule)
| set | where | rows | purpose |
|---|---|---|---|
| `qrs` | smoke, gpu:2, 2 rounds | rested, 148 SMs: Rp with k = 1, 2, 4, 8, 16, 64 (rw = 32). Window sweep rw = 8, 16, 32, 64, 96, 128, 192 MB at k = 64. Rates on 52 and 84 SMs for k = 1, 4, 16 | the rate and clock for each k; where the window stops fitting in L2 (B200's usable L2 is not measured yet); k = 1 must equal Yp (7.5 TB/s) and k = 64 must equal Zp (11.8 TB/s) |
| `qrk` | main, 8 GPUs, 5 rounds | for k in {1, 2, 4, 8, 16, 64}: Ap-Rk, S64-Rk, S96-Rk. The pool holds 300 ms of Rk on 148 rested SMs (from qrs) | **the main result**: the cap part of the SM split as a function of k. k = 1 must reproduce S96-Y (-7.8 %), k = 64 must reproduce S96-Z (+5.9 %) |
| `qrt` | the same job | for k in {1, 4, 16}: A and B10 (MMA in 10 ms chunks, Rk between) | the cap part of time-chunking as a function of k (Y: -2.6 %, Z: +4.9 %) |

Estimated cost: qrs about 10 min on 2 GPUs; qrk and qrt together about 25-30 min on 8 GPUs, `-p priority` first.

### Analysis (analysis/schedule_reuse.py, reusing schedule_gemv.py)
- For each k: the rate (TB/s of W used), the HBM rate (rate / k), the clock, the effective s, and the energy.
- The gain, the cap part and the MMA clock as functions of k, for the split and for chunking.
  The main figure is cap part against k, with Y and Z from job 25766 as the end points.
- **The crossover k\***: the smallest k with a claimable positive cap part. This is the number the real-workload screen uses.
- Also: does the zero-data overlap gain fall as k grows? The prediction is yes, because the rate curve becomes linear in the
  SM count. Check it with the split model (the one that matched the zero-data Y split within 1 %), fed with the qrs rates.

### Limits to state in the results
- **Eviction is not tested.** Our MMA reads its operands from shared memory only, so it never touches L2. A real GEMM streams
  A and B through L2 and can evict the window. Thus the k axis here is the best case for reuse across a GEMM.
  A real-GEMM check (cuBLAS GEMM, then a GEMV over a prefetched window) is a separate small test, after this one.
- The x vector is in registers and has one column. A batched GEMV (many x vectors) raises the arithmetic intensity, which
  is not the same as k. The screen keeps the two apart.

### Not in this plan
- An order lever with a prefetch in the slot and its reuse much later (it needs the eviction answer first).
- Window sizes above L2, apart from the qrs window sweep.

## Part 2: real-workload screen (draft, paper only)

How to read the table:
- **k** = how many times each byte of the light operand is used for each HBM read of it, in that phase.
- **Class**: Y if k is about 1 (HBM-bound; the cap takes away from overlap gains); Z if k is large (expect cap gains);
  "mid" between them (placed on the qrs/qrk curve once k\* is known).
- Sizes come from public model configurations and are estimates. Profiling must confirm them.

| # | workload | heavy phase (MMA-bound when) | light phase | light operand, size | k per HBM read | class | screen verdict |
|---|---|---|---|---|---|---|---|
| 1 | LLM serving, chunked prefill (Sarathi-Serve, vLLM) | the mixed prefill and decode batch GEMM (MMA when the chunk has hundreds of tokens) | decode attention over the KV cache. The decode tokens' linear layers are fused into the chunk GEMM, so they are not a GEMV | the KV cache, from MB to GB per sequence | about 1 | Y | profile: the main case for an overlap-with-cap story, not a cap-gain claim |
| 2 | prefill and decode on split SMs (NanoFlow, POD-Attention) | prefill GEMMs | decode attention, decode GEMVs at small batch | the KV cache plus all of the weights (GB) | about 1 | Y | the same as our S-Y rows. Predict the overlap gain from the split model; the cap part is negative |
| 3 | speculative decoding (EAGLE, draft model, Medusa, MTP) | target verify (MMA only if batch × (draft length + 1) is about 300 tokens or more) | draft steps | a draft layer of 0.4-0.9 GB or a 1B draft of 2.5 GB, plus an LM head of about 1 GB (128k × 4096) | 1 per draft step (the weights are re-read every step; they do not fit in L2) | Y | one profile, to confirm Y and that the natural order (verify, then draft) is already the good order |
| 4 | multi-LoRA serving (Punica, S-LoRA) | the base-model GEMM on a large batch | the batched LoRA GEMV (BGMV / SGMV) | rank 16 at hidden 4096: about 0.25 MB per projection, about 50-60 MB for each adapter over all layers | the number of tokens on that adapter in the step. The base weights pass through L2 between layers, so reuse across steps is unlikely | mid | a candidate: the adapters are small, but the reuse is set by the batch mix. Needs k\* |
| 5 | RL with a small policy (a learner and actors on one GPU, e.g. GPU physics simulation) | learner training (MMA at a large batch) | actor inference every environment step, often at a small batch | a 1-20 M parameter policy: 2-40 MB in bf16 | the number of steps the window stays in L2 (large if the simulator does not evict it) | Z | **the best Z candidate**: profile the L2 hit rate of the actor |
| 6 | RNN / LSTM inference (streaming speech, RNN-T predictor) | the input projection GEMM over the sequence | one recurrent GEMV per timestep | an LSTM at hidden 2048: 4 × 2048² × 2 B = 32 MB | the number of timesteps (100s) | Z | a clean Z case, but a niche workload today |
| 7 | mixed-precision LU and iterative refinement (HPL-MxP), Krylov solvers | the low-precision LU on tensor cores | GMRES / CG: repeated GEMV on the same matrix | the local matrix: Z only if it is 32-100 MB or less (e.g. batched small systems); HPL itself uses all of the memory | the number of iterations | Z (small) / Y (HPL) | a candidate for batched small solves only |
| 8 | MoE decode (DeepSeek-V3 class) | the attention and dense parts at batch | the routed experts with a few tokens each | one expert: 3 × 7168 × 2048 in fp8, about 44 MB | the tokens per expert in the step; read once per step | Y / mid | low priority: the same as row 2 for the cap |
| 9 | training: backward pass, then the optimizer | the backward GEMMs | the Adam update (elementwise, not a GEMV) | weights and optimizer state (GB) | 1 | copy | already answered by the copy results (no cap gain) |
| 10 | recommendation (DLRM) | the MLP layers | the embedding gathers | tables of GB | about 1 | Y / copy | skip |

### Shortlist after the screen (to profile after qrk gives k\*)
1. **RL with a small policy (row 5)**: the most likely real Z case.
2. **Multi-LoRA (row 4)**: a real and common case. Its class depends on k\* against the tokens per adapter.
3. **Chunked prefill or a prefill/decode split (rows 1-2)**: the most important Y case. The claim would be "the overlap gain
   with the cap taken out", not a cap gain.
4. **Speculative decoding (row 3)**: one profile only, to confirm the Y class and the order.

Profiling method for each shortlisted workload (Nsight Systems and Nsight Compute, one GPU job each): the time per kernel,
the DRAM and L2 bytes, the achieved FLOP/s, the SM clock, the gaps between kernels, and the L2 hit rate of the light kernel
(this gives k directly). Then the steps in the earlier answer: place it on the k curve, estimate the largest cap gain
(stop if it is below 3 %), replay it in build/schedule, and only then change the real system.
