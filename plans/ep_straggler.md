# Plan: power cap and the EP straggler in MoE prefill

Written 2026-11-24, before any EP run. Branch `ep-power`. All code and notes for this study are in `ep/`.

## Question

In expert parallelism (EP), the GPU with the most routed tokens (the straggler) sets the time of each MoE layer.
That GPU also does the longest run of heavy MMA work, so it is the GPU most likely to reach the power limit and decrease its SM clock.

1. Does the power limit increase the step time more than the token imbalance alone does?
2. Does the answer depend on the kind of skew: the same GPU is the straggler in all layers (persistent), or a different GPU in each layer (rotating)?
3. Does it depend on the regime: one prefill pass after the GPU rests, or a steady stream of prefill passes (a disaggregated prefill node)?
4. Does it depend on the expert shape (large compute-bound experts against small experts)?
5. Does the result change with the EP degree (EP2, EP4, EP6)?

## Why prefill

Decode sends few tokens to each expert, so the expert GEMMs are memory-bound and stay far below the power limit.
Prefill sends thousands of tokens to each expert, so the expert GEMMs are compute-bound.
The single-GPU study found that the clock decreases after about 40 ms of MMA work (`results/limits_single_burst.md`),
and that light duty cycles also decrease the clock (`results/duty_cycle.md`).

## Method: own schedule, production kernels

The harness (`ep/harness/`) builds MoE layers from the kernels that production engines use. We set the routing, the data, and the schedule.

One layer on each rank:

1. Attention: FlashInfer causal prefill. The same load on all ranks. A stand-in for the model attention, sized to the model.
2. Dispatch: DeepEP `EPBuffer.dispatch` (normal mode, expanded layout aligned for DeepGEMM).
3. Expert GEMMs: DeepGEMM `m_grouped_fp8_fp4_gemm_nt_contiguous` (gate_up), SwiGLU, FP8 cast, the same GEMM (down).
4. Combine: DeepEP `EPBuffer.combine`.

A pass is L layers. The routing (`topk_idx` for each token, each layer, each pass) comes from a routing generator, not from a router.
If DeepEP does not run on this node, the fallback is `torch.distributed.all_to_all_single` over NCCL, and the results say so.

### Models (MoE shapes only)

| Key | Model | hidden | expert inter | experts / top-k | layers | local experts at EP4 |
|---|---|---|---|---|---|---|
| `v4pro` | DeepSeek-V4-Pro | 7168 | 3072 | 384 / 6 | 61 | 96 |
| `v4flash` | DeepSeek-V4-Flash | 4096 | 2048 | 256 / 6 | 43 | 64 |
| `qcnext` | Qwen3-Coder-Next | 2048 | 512 | 512 / 10 | 48 | 128 |

The shapes are in `ep/harness/shapes.py`, with the source of each value.

### Axes

| Axis | Values |
|---|---|
| Skew kind | none; rotating (a different straggler rank in each layer); persistent (the same straggler rank in all layers and passes) |
| Imbalance (straggler tokens / mean tokens) | 1.0, 1.2, 1.5, 2.0 |
| Regime | rested (one pass after 2 s idle); stream (passes back to back for 10 s, measure after the first 1 s) |
| Data | urand; zero (same routing, same shapes; the GPUs stay far below the limit) |
| Tokens per rank | 16384 (main); 4096 (short pass) |
| EP degree | EP4 (main); EP2 and EP6 (`v4pro` only: 384 experts split in 2 and 6) for question 5 |

### Measurements for each rank

- CUDA events around each stage of each layer: the time of attention, dispatch, expert GEMMs, combine.
- NVML at 1 ms in a separate process: SM clock, instant power, clocks-event reasons, energy counter.
- The power-violation counter (`nvmlDeviceGetViolationStatus`, power policy) at the start and end of each run.
- The routed token count of each rank and expert in each layer (from the routing generator, and checked against the DeepEP receive counts).

### Result metrics

- Inflation = step time (urand) / step time (zero), for each skew, imbalance, regime, model.
- Imbalance-only prediction: the step time of the zero run scales with the straggler token count; the urand run should do the same if the limit has no effect.
- Cap effect = (inflation at imbalance x) - (inflation at imbalance 1.0), and the straggler GEMM time against its token count.
- Energy per token (energy counter) and the share of time at the power limit (violation counter) for each rank.

### Controls and checks

- Zero data with the same routing: same work, low power. The single-GPU study used this control (`kernel/README.md`).
- The same routing tables for urand and zero, from a fixed seed.
- Each config 3 times; the order of configs is shuffled so that time-of-run effects do not line up with an axis.
- 2 s idle before each rested run; the run is rejected if NVML shows a power reason in the last 100 ms of the idle time (as in the single-GPU study).
- GPU on bus 43 is broken; the job requests GPUs by index (`--gres=gpu:idxN:1,...`) without it, and `ep/env/gpus.sh` checks the bus ids.

## Stages

| Stage | What | GPUs | Estimate |
|---|---|---|---|
| 0 | Smoke: env, DeepGEMM shapes, FlashInfer, DeepEP 2 ranks (`ep/jobs/smoke.sbatch`) | 2 | 0.3 GPU-h |
| 1 | Harness smoke: one config of each model on 4 ranks, urand and zero, both regimes | 4 | 0.5 GPU-h |
| 2 | Main grid at EP4: 3 models x 7 skew settings x 2 regimes x 2 data x 3 repeats | 4 | about 6 GPU-h |
| 3 | EP degree check: `v4pro`, EP2 and EP6, persistent and none, 1.5x | 2 / 6 | about 3 GPU-h |
| 4 | Real-model check: SGLang EP4 on long prompts (a model that fits on 4 B200), record routing, replay it in the harness | 4 | about 4 GPU-h |

Stages 2 to 4 go to the `background` partition (more than a few GPU-hours).

## Limits of the method

- The attention is a stand-in. The models use other attention kinds (V4: DeepSeek attention; Qwen3-Coder-Next: Gated DeltaNet and gated attention).
- The routing is set, not learned. Stage 4 replays real routing to check this.
- One node, NVLink only. Multi-node EP (RDMA) is not tested.
- No shared expert in the harness (it has the same load on all ranks).
- DeepGEMM has `kTensorCoreUtilControl`, which decreases tensor-core use to keep the clock high. The plan uses the default; a run with it set is a possible follow-up.
- DeepGEMM also has a fused Mega MoE kernel (dispatch, GEMM, combine in one kernel). The plan uses the separate kernels; Mega MoE is a possible follow-up.

## Data and records

- Data: `$EP_DATA` = `/scratch/$USER/b200pl/ep-data/<stage>/<job>/`.
- Job logs: `ep/logs/` (not in git).
- Results: `ep/results/<name>.md`, with the job numbers, as in `results/`.

## Changes after the smoke runs (2026-11-24, `ep/results/smoke.md`)

- Attention backend: FlashInfer `cute-dsl` (1.5 PFLOP/s), not the default (0.4 PFLOP/s). The qcnext stand-in uses d=128 (32/4 heads).
- SwiGLU and FP8 cast: one Triton kernel (`ep/harness/act_quant.py`), as in production engines.
- Dispatch input: FP8 with UE8M0 scales, row-major; the expert GEMMs use the per-row expert layout.
- DeepEP runs with `EP_DISABLE_GIN=1` (NVLink only).
- A v4pro pass at 16384 tokens per rank takes about 0.7-1.2 s, so the "rested" regime is one long pass, not a short one.
  The 4096-token setting is the short-pass case.

## TP arm (added 2026-11-24)

Question: with the same model, batch and GPUs, does the power limit cost TP MoE prefill more or less than EP?
Harness `ep/harness/moe_tp.py`, job `ep/jobs/tpcmp.sbatch`, table `ep/analysis/tp_vs_ep.py`.

- Same global batch: tokens_per_rank x ranks (65536 at 4 ranks), the same sequences, the same routing (the EP tables of all ranks joined).
- Same per-GPU FLOPs: attention heads split by tp; every rank holds all experts with inter/tp (Megatron split).
- TP layer: attention -> all-reduce (stands in for o_proj) -> permute (Triton) -> DeepGEMM gate_up, fused SwiGLU+FP8, down ->
  weighted unpermute (Triton) -> all-reduce. EP layer: attention -> DeepEP dispatch -> experts -> combine (moe_ep.py).
- In TP the routing skew does not make a rank straggler (all ranks do the same work); it only changes the expert sizes.
- Not modelled in either arm: projections, norms, router, shared experts, compute/comms overlap. TP all-reduces are bf16 NCCL.
- First comparison: grid epcheck (none 1.0, persistent 1.5; rested, stream; urand, zero), 2 repeats, 3 models, EP4 vs TP4.
