# DeepSeek-V4-Pro prefill under the 1000 W cap: EP8 vs TP8, production kernels, real trace (2026-11-27)

Setup (PLAN.md, attn/README.md, capture/README.md): Lor 8x B200 VM `sbx_01M8D1DJE3N9MW4BC2269A51A8` (1000 W limit, driver
620.70.06), SGLang 0.5.23 stack. One pass = 8 real prompts x 16384 tokens = 131072 tokens through 61 layers.
- Attention: SGLang's DeepSeek-V4 MQA path (FP8 projections, compressor, FP8 indexer + top-1024, FlashMLA sparse prefill
  with window 128 + attn sink, grouped O projection). TP8: 16 local heads padded to 64, indexer replicated (as SGLang).
- MoE: router (bf16->fp32 GEMM, sqrt-softplus, biased top-6 / hash layers 0-2) + routed experts (FP4) + FP8 shared expert.
  EP paths: G1 = DeepEP + DeepGEMM grouped GEMMs; M = DeepGEMM Mega MoE with the shared expert fused (SGLang weight prep);
  G2 = FlashInfer trtllm fused MoE + NCCL all-gather / reduce-scatter. TP: FlashInfer fused MoE at I/8 + NCCL all-reduce.
- EP8 = data-parallel attention, rank r runs prompt r (one 16384-token forward per layer). TP8 = every rank runs all 8
  prompts as 8 forwards of 16384 tokens (SGLang's B200 chunked-prefill size), 1/8 of heads and columns.
- Inputs: real hidden states and real routing / indexer choices captured with DeepSeek's reference code (8 prompts: 4
  PG-19 books, 2 C files, 2 RFCs; top-1 next-token accuracy 0.935). Real weights: 16 distinct layers on GPU, each layer uses
  the nearest one with its compress ratio (memory); replayed choices stay per layer.
- Zero-data reference: zero weights and inputs. Every data-dependent choice is replayed from the trace in every mode
  (MoE top-k incl. hash layers, indexer top-k); the router reads the real activations in zero runs (its output is replaced).
  Live routing on zero input sends every token to the same 6 experts (61, 11, 266, 314, 66, 161) and degenerates the
  indexer, which is why the replay is required (demo row below).
- Runs v4b (arm order TP, G2, M, G1) and v4c (G1, M, G2, TP), each: stream (12 s back to back) and rested (2 passes after
  3 s idle), real and zero, 3 repeats, shuffled; + probe runs (in-kernel clock) and, in v4b, the no-replay demo.
  Data: /scratch/garv901/b200pl/ep-data/v4/ (v4results.tgz small files, v4data_all.tar everything).

## Result (stream; v4b and v4c agree to 0.001)

| arm | zero ms/pass | real ms/pass | R raw | R_eq | clock real / zero, experts | energy real/zero | power-limit time |
|---|---|---|---|---|---|---|---|
| EP8 + G1 (DeepEP + DeepGEMM) | 1076 | 1337 | 1.242 | **1.219** | 1758 / 1918 MHz | 1.53 | 100 % |
| EP8 + M (Mega MoE) | 805 | 1080 | 1.343 | **1.294** | 1448 / 1867 MHz | 1.47 | 100 % |
| EP8 + G2 (FlashInfer + AG/RS) | 1126 | 1363 | 1.211 | **1.189** | 1694 / 1910 MHz | 1.51 | 100 % |
| TP8 (FlashInfer, I/8) | 3247 | 3600 | 1.108 | **1.067** | 1765 / 1891 MHz | 1.48 | 96 % |

R_eq replaces the zero run's indexer-stage and router-stage times by the real run's (both are selection kernels whose
output is replayed, and their run time depends on the values: the indexer top-k is 5-10 % slower on all-tied zero scores,
and the m_router stage still measured 3.5-4.4x shorter in zero runs although the router alone benchmarks the same on real
and zero input (0.49 / 0.65 ms; cause not found)). R_eq is the conservative number; the truth is between R_eq and R raw.
Rested (one pass after 3 s idle): R_eq 1.18-1.20 (G1), 1.29-1.31 (M), 1.14-1.17 (G2), 1.04-1.06 (TP); the cap acts from
the first layer, as in the earlier studies.

**Absolute: EP8 is 2.6-3.3x faster than TP8 with real data** (1080-1363 vs 3600 ms per 131072-token pass), and the cap
does not change that ranking. The best EP path (Mega MoE) loses the most to the cap but is still the fastest, 24 % faster than G1.

## Where the time and the loss are (stream, rank 0, ms per pass, zero -> real)

- EP8 + M: attention projections 113 -> 137, indexer+compressor 51 -> 55, sparse attention 123 -> 164, O projection 170 ->
  227, MoE 338 -> 460. Clocks (real): 1440-1570 MHz in every compute stage vs 1830-1910 zero.
- EP8 + G1: MoE 609 -> 770, sparse attention 123 -> 142, O projection 170 -> 213; clocks 1660-1760 real.
- TP8: attention projections 225 -> 248, indexer 409 -> 370, sparse attention 703 -> 726 (clock 1843 vs 1847: not
  slowed), O projection 189 -> 208, all-reduces 623 -> 721 (full clock 1965; the 1.12-1.19x is waiting for slower peers /
  payload), MoE 1024 -> 1092. TP8 spends about half of its time (53 % with zero data) in work that draws little power (padded sparse attention, the
  replicated indexer, two 1.9 GB all-reduces per layer-chunk) and its narrow I/8 expert GEMMs draw less, so it sits at the
  power limit 96 % of the time yet slows only 7-11 %.

## Zero-data method checks
- Replay hashes of the per-expert token counts and the indexer choices are logged per run (identical across modes).
- Naive zero data (live router and indexer on zero input), EP8 + G1, v4b: zero 1036 vs 1076 ms with replay, R 1.298 vs
  1.242: naive zero data overstates the cap loss by ~5 points here.
- Earlier bug, fixed before v4b: zero inputs were re-allocated and zero-filled every layer (a 1.9 GB memset per TP
  layer-chunk), which made TP's zero runs 237 ms longer (run v4a, TP R 1.036 -> 1.108 after the fix). GPU-busy profiling
  (torch.profiler) showed the GPU is busy 99 % of the pass in both modes (no CPU bubbles).

## Limits
- No overlap (no two-batch overlap / DBO), no hyper-connections or norms between sub-blocks, router/top-k glue in torch.
- 16 distinct real-weight layers (memory); real vs random weights differed by <1 % in earlier runs.
- One VM, one set of 8 GPUs; three runs (v4a with the zero-memset bug, v4b, v4c).
- Power numbers from NVML on each rank's own GPU (earlier harness sampled GPU 0 for every rank; fixed here).
