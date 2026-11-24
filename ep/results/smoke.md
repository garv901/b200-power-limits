# Smoke results

Stage 0 and the first part of stage 1 of `plans/ep_straggler.md`. These runs check that each part works.
The run counts are small (one repeat, short streams), so the speed numbers are first looks, not results.

| Job | GPUs | What |
|---|---|---|
| 25304 | 2 | Cancelled: the sampler process ran the smoke script again (no `__main__` guard). Fixed. |
| 25306 | 2 (idx3 = bus 61, idx5 = bus C3) | Env, DeepGEMM shapes, FlashInfer fa2, DeepEP 2 ranks (failed: Gin) |
| 25307 | 2 | DeepEP with `EP_DISABLE_GIN=1`, fused act-quant, attention backends; harness check failed (fixed in 25315) |
| 25315 | 3 (idx5-7), interactive | Harness check of the 3 models, short runs (EP3 v4pro, EP2 v4flash and qcnext) |
| 25316 | 4 | EP4: DeepEP, NVML call rate, harness check of the 3 models, short runs (see below) |

Data: `/scratch/garv901/b200pl/ep-data/{smoke,smoke4,dev}/`.

## Environment

- NVLink between the GPUs (NV18). NCCL runtime 2.32.6 (job 25306 log).
- DeepEP needs `EP_DISABLE_GIN=1`. Without it, `EPBuffer` fails with `NET/IB/GIN: allgather failed` (job 25306).
  With it, DeepEP's own test passes on 2 ranks (job 25307).

## DeepGEMM: FP8 grouped GEMM on each model's EP4 prefill shape (job 25306, 1 GPU)

16384 tokens per rank, same token count on each local expert. Diff = DeepGEMM's `calc_diff` against a BF16 reference: 7e-4 for all GEMMs (FP8 error).

| Model | local experts | tokens / expert | gate_up TFLOP/s | down TFLOP/s |
|---|---|---|---|---|
| v4pro | 96 | 1024 | 2480 | 1749 |
| v4flash | 64 | 1536 | 2725 | 2629 |
| qcnext | 128 | 1280 | 2403 | 1451 |

2 s of back-to-back expert layers (gate_up, torch SwiGLU and FP8 cast, down), random against zero data:

| Model | layers/s urand | layers/s zero | MHz urand | MHz zero | power W urand | power-limit time urand (of 2 s) |
|---|---|---|---|---|---|---|
| v4pro | 97.6 | 120.6 | 1672 | 1965 | 923 | 1164 ms |
| v4flash | 198.8 | 214.8 | 1942 | 1965 | 920 | 908 ms |
| qcnext | 537.1 | 532.6 | 1965 | 1965 | 846 | 0 ms |

Zero data never reaches the limit (0 ms) and keeps 1965 MHz. In this run the torch SwiGLU and cast took about 40 % of a v4pro layer.
The harness uses a fused Triton kernel instead (below).

## Fused SwiGLU + FP8 cast (job 25307)

`ep/harness/act_quant.py` gives the same FP8 bytes and the same scales as the torch reference (0 mismatches) at 3 shapes.
v4pro shape (98304 x 3072): 1.22 ms fused, 4.72 ms torch.

## Attention backends (job 25307, causal, 16384 tokens, BF16)

| Backend | hq/hkv/d = 64/8/128 | 16/2/256 |
|---|---|---|
| fa2 (FlashInfer default) | 399 TFLOP/s | 356 TFLOP/s |
| cutlass | 1239 TFLOP/s | no d=256 |
| cute-dsl | 1515 TFLOP/s | no (shared memory) |
| cudnn, trtllm-gen | not run (API / no variable length) | |

The harness uses cute-dsl. The qcnext stand-in uses 32/4/128 (the same FLOPs as 16/2/256).

## Harness check (job 25315)

Persistent skew, imbalance 1.5. Round trip: dispatch, identity experts, combine, against the input. GEMM: expert 0 on the received rows against BF16.

| Model | EP | round-trip diff | GEMM diff | straggler rows / other rows |
|---|---|---|---|---|
| v4pro | 3 | 2.4e-7 | 1.4e-6 | 163840 / 98048 |
| v4flash | 2 | 8.3e-7 | 1.4e-6 | 163840 / 65536 |
| qcnext | 2 | 2.0e-6 | 1.4e-6 | 263680 / 131072 |

Three fixes were needed (all in the code now):
1. DeepGEMM does not take DeepEP's TMA-aligned column-major scales: dispatch with row-major scales.
2. DeepGEMM's SM100 path needs UE8M0 (power of two) scales; DeepEP's test cast makes float scales and the scale transform kernel faults.
   The harness casts the dispatch input with `deep_gemm.utils.per_token_cast_to_fp8(use_ue8m0=True)`, as SM100 pipelines do.
3. DeepGEMM faulted with DeepEP's prefix-sum layout in our first try; the harness converts it to the per-row layout (`psum_to_row_layout`).
   The fault was found to be item 2, so the prefix-sum layout may work too. Not tested again.

## First short runs (job 25315)

Pass = 61 layers (v4pro), 43 (v4flash), 48 (qcnext); 16384 tokens per rank. Median pass time (ms), all ranks the same (the straggler sets it).
One repeat; stream = 4 s or 3 s.

| Model, EP | config | zero | urand | urand / zero | MHz urand (median) |
|---|---|---|---|---|---|
| v4pro, 3 | none, rested | 693 | 901 | 1.30 | 1965 |
| v4pro, 3 | none, stream | 693 | 905 | 1.31 | 1597-1612 |
| v4pro, 3 | persistent 1.5, rested | 891 | 1213 | 1.36 | 1965 |
| v4pro, 3 | persistent 1.5, stream | 891 | 1184 | 1.33 | 1560 |
| v4flash, 2 | persistent 1.5, stream | 317 | 381 | 1.20 | 1762 |
| qcnext, 2 | persistent 1.5, stream | 221 | 240 | 1.09 | 1935 |

Notes on these numbers:
- A v4pro "rested" pass is about 1 s long, so it is not short: the power limit acts during the pass. The NVML median clock of 1965 MHz in rested runs
  comes from the coarse sampling (next note) and the idle time before the pass; the violation counter shows 0.9-1.7 s at the limit.
- The NVML sampler gets one sample in 16-50 ms (median), not 1 ms, and is slower under load. Stage and pass times (CUDA events) and the
  violation counter are exact. Job 25316 times each NVML call to find the slow one.

## EP4 (job 25316, GPUs idx3/5/6/7 = bus 61, C3, D1, DF)

- DeepEP test on 4 ranks: pass.
- Harness check, persistent 1.5: round-trip diff 6.8e-8 to 6.6e-7, GEMM diff 1.38e-6 on all ranks of all 3 models.
- NVML call time (median, idle and busy the same): SM clock, instant power, power usage, clock reasons < 0.01 ms; violation counter 0.32 ms;
  **energy counter 3.3-3.5 ms (p90 7.5 ms)**. The energy call limited the sampler. The sampler now reads energy every 100 ms only
  (not yet run on a GPU at the time of writing).

Short runs, one repeat, median pass ms (all 4 ranks agree to 0.1 %):

| Model | config | zero | urand | urand / zero | straggler experts ms urand / zero | MHz urand | limit time per rank (urand) |
|---|---|---|---|---|---|---|---|
| v4pro | none, stream (4 s) | 694 | 891 | 1.28 | - | 1612 | 3.2-3.8 s of ~4.5 s |
| v4pro | persistent 1.5, stream | 882 | 1177 | 1.33 | 822 / 593 | 1552-1568 | 3.9 s |
| v4pro | persistent 1.5, rested (2 passes) | 882 | 1172 | 1.33 | 823 / 593 | (coarse) | 1.2-1.6 s |
| v4pro | none, rested (2 passes) | 818 | 888 | (1.09) | - | (coarse) | 1.1 s |
| v4flash | persistent 1.5, stream | 319 | 377 | 1.18 | 251 / 205 | 1800-1807 | 2.9-3.4 s |
| qcnext | persistent 1.5, stream | 238 | 254 | 1.07 | 124 / 120 | 1965 | 0.46 s |

- The v4pro "none, rested, zero" run (818 ms) is slower than the same config in the stream (694 ms), and its rank expert times differ
  (421-509 ms). Rested runs here have 2 passes and the median includes the first pass after the 2 s idle. To check in stage 1:
  the first pass after idle (clock ramp from 120 MHz idle, allocator), and whether rested runs need a short warm pass that is not recorded.
