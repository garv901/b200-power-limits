# ep/v4/attn: DeepSeek-V4-Pro attention on SGLang's SM100 prefill kernels

`v4attn.py` holds `V4Attention`: one V4-Pro attention sub-block (`Attention.forward` with its Compressor
and Indexer) for prefill from position 0. It follows `MQALayer.forward` in
`sglang/srt/models/deepseek_v4.py` (SGLang 0.5.23) on the default CUDA / SM100 / V4 path. Underneath it
uses SGLang's own objects: `DeepseekV4AttnBackend`, `DeepSeekV4TokenToKVPool`, `Compressor` and
`C4Indexer` (with stand-in linears). So the metadata kernels, the paged FP8 KV layout, the compressor
plans, the indexer and the sparse-prefill workspace are all SGLang's code. They are not
re-implementations.

## Use

```python
import sys; sys.path.insert(0, "ep/v4/attn")
from v4attn import V4Attention, load_attn_weights
W = load_attn_weights(None, 10)          # or a snapshot dir / model.safetensors.index.json; reads one shard
att = V4Attention(10, W, tp_rank=0, tp_size=1, data="real")   # 'urand' | 'zero'
out = att.forward(x, [16384], idx_topk=None, mark=None)        # x (T, 7168) bf16 -> (T, 7168) bf16
att.last_idx_topk                         # (T, 1024) int32, compressed index within the prompt, -1 invalid
```

- Python: `/scratch/garv901/scenhunt/sgl/bin/python`. The first call JIT-compiles kernels (about a minute,
  cached after that).
- `data='urand'`: every weight is redrawn with its real tensor's statistics. For FP8 weights the E4M3
  codes are drawn with the std of the real codes, and the real E8M0 block scales are kept. Other tensors
  get the real mean and std. `data='zero'`: all weights are zero and the scales stay valid. `urand` and
  `zero` still need the real `weights` dict, because shapes and statistics come from it.
- `idx_topk`: the indexer kernels always run, then the replayed choice overwrites the indexer output
  (`c4_sparse_raw_indices`) before the attention. `last_idx_topk` still holds the live choice: it is
  copied before the overwrite (`att.keep_live_choice = False` skips that copy).
- `mark(k)`: k = 0 start, 1 after the q/kv projections and the SWA-cache store, 2 after the indexer and
  compressor, 3 after the sparse attention, 4 after the O projection.
- `tp_size > 1`: returns this rank's partial `wo_b` output. The caller all-reduces it.
- Forward granularity: SGLang's compressor plan caps one forward at 65536 tokens (`ragged_id` is a
  uint16). The B200 default `chunked_prefill_size` is 16384. So `forward` packs prompts into SGLang
  forwards of at most `max_forward_tokens` (default 16384) tokens. Stage 1 and stage 4 run over all T
  tokens at once. Stages 2 and 3 run once per forward group. The marks still bracket whole stages.
  Metadata is built once per `seq_lens` and cached (production builds it once per forward for all layers).
- Only compressed layers are supported (ratio 4 or 128, which is all layers 0..60).

## Kernels (SM100, defaults of SGLang 0.5.23)
Versions: torch 2.14.1, sglang 0.5.23, sglang-kernel 0.4.10, sgl-deep-gemm 0.2.3.post2, sgl-flash-mla 1.0.0,
flashinfer 0.7.2, tilelang 0.1.12 (tilelang is not used on this path).

| stage | op | kernel |
|---|---|---|
| 1 | wq_a + wkv fused (`SGLANG_OPT_FUSE_WQA_WKV`), 7168→2048 | `sglang_per_token_group_quant_fp8` (UE8M0) + DeepGEMM `fp8_gemm_nt` (128×128 FP8 blocks) |
| 1 | q_norm | flashinfer `rmsnorm` (via sgl_kernel) |
| 1 | wq_b 1536→H·512 | DeepGEMM FP8 (as above) |
| 1 | per-head q RMS + RoPE | JIT `FusedQNormRopeKernel` (`fused_q_norm_rope`) |
| 1 | kv_norm + RoPE + FP8 quant + paged SWA store | JIT `FusedKNormRopeFlashMLAKernel` (V4 layout: 448 FP8 + 64 BF16 rope + 8 B of scales = 584 B/token) |
| 2 | indexer weights_proj 7168→64 | BF16 `F.linear` (cuBLAS) |
| 2 | indexer wq_b 1536→8192 | DeepGEMM FP8 |
| 2 | indexer q RoPE + Hadamard + FP8 quant | JIT `FusedQIndexerRopeHadamardQuantKernel` |
| 2 | compressor wkv_gate (indexer: 7168→512, core: 7168→2048 for c4, 1024 for c128) | `linear_bf16_fp32` (cuBLAS, fp32 output) |
| 2 | compression | JIT `FlashCompress{4,128}Kernel::run_prefill` (+ the `plan_compress_prefill` planner) |
| 2 | norm + RoPE (+ Hadamard for the indexer) + FP8 store | JIT `FusedNormRopeKernel` (`compress_norm_rope_store`) |
| 2 | indexer logits | DeepGEMM `fp8_mqa_logits` (non-paged path: batch 1 and ≥8192 rows; the paged `fp8_paged_mqa_logits` otherwise) |
| 2 | top-1024 | JIT `topk_transform_paged_v2` (sgl-kernel top-k v2) |
| 3 | gather + dequant of SWA and compressed KV into the BF16 workspace | `dequantize_k_cache_paged_dsv4`, plus the Triton `combine_topk_swa_indices` for each layer |
| 3 | sparse attention, window 128 + compressed indices + attn_sink | `flash_mla_sparse_fwd` (sgl-flash-mla 1.0.0) |
| 4 | inverse RoPE | JIT `FusedQKRopeKernel` (`fused_rope_inplace`, inverse) |
| 4 | wo_a, grouped | `sglang_per_token_group_quant_fp8_dsv4_wo_a` + DeepGEMM `fp8_einsum` recipe (1,1,128) |
| 4 | wo_b 16384→7168 | DeepGEMM FP8 |

The FP8 indexer is used (`--enable-deepseek-v4-fp4-indexer` defaults to off). The attention backend is
`flashmla` (`flashmla_mega` is for V4.1 only). The KV layout is V4 (`SGLANG_DSV4_KV_LAYOUT` defaults to
v4). Multi-stream overlap applies only under CUDA-graph capture, so prefill runs on a single stream.

## TP (attention TP, as SGLang does it)
- wq_b, attn_sink: column-split over heads (rank r gets heads r·H..). wo_a: column-split over O groups.
  wo_b: row-split over the matching input columns.
- **Padding:** FlashMLA SM100 takes only 64 or 128 query heads. SGLang (`MqaAttentionBase._kernel_num_heads`)
  pads the local heads to 64 when there are 64 or fewer, otherwise to 128. The padded heads get sink 0
  and their output is dropped. TP2 has 64 heads and no padding. **TP4 (32 heads) and TP8 (16 heads)
  run 64 heads, so TP8 does 4× the useful attention work.** On CUDA, SGLang V4 fills the pad from
  `new_empty` (stale memory). Here it is one persistent zeroed buffer per instance, as V4.1's
  `_zero_padded_q` does: the work is the same and the pad holds zeros in every data mode.
- **Indexer replicated:** `C4Indexer` uses `ReplicatedLinear` and `n_local_heads = n_heads`. Every TP rank
  runs the full 64-head indexer, its compressor and the top-k for all tokens. The core compressor and
  wqkv_a (7168→2048) are also replicated.
- TP8 rank share of an 8×16384 batch, layer 10: stage 2 takes 11.6 ms (EP: 1.6 ms per rank) and
  stage 3 takes 22.3 ms (EP: 3.9 ms).

## Validation (B200 on cayenne, job 25719; dev runs in job 25716)
Input: `randn`, RMS-normalised, times the layer's real `attn_norm` weight (the input of
`Attention.forward`). T = 16384, one prompt. Reference: `ref_torch.py`, a plain-torch port of DeepSeek's
`inference/model.py` + `kernel.py` with the same quantisation simulation (FP8 activations into the FP8
GEMMs, FP8 non-rope KV, FP4-simulated indexer q/k, BF16 P before PV).

| check | layer 10 (c4) | layer 11 (c128) |
|---|---|---|
| rel. L2 error vs reference, each using its own indexer | 0.144 | 0.037 |
| rel. L2 error, same indices (reference's choice replayed) | 0.0365 | n/a |
| indexer vs reference: mean Jaccard / identical sets (2457 rows that choose) | 0.889 / 0.08% | n/a |
| TP2 / TP4 / TP8: Σ rank partials vs tp1 (rel. L2) | 0.0025 / 0.0025 / 0.0025 | 0.0024 / 0.0023 / 0.0050 |

The indexer gap is expected. The reference simulates FP4 for the indexer q/k (QAT), while SGLang's
default indexer is FP8, so the top-1024 sets overlap by about 89%. Most of the 14% end-to-end gap on
layer 10 comes from this, because with the same indices the error is 3.7%. The TP ranks' indexer choice
is the same set as tp1's. Only the order differs: the top-k output order is not deterministic.

### Timing, ms per layer (CUDA events at the marks, 2 s back-to-back, no power cap set)
FLOPs = 2·M·N·K of the matmuls. Attention counts QKᵀ + PV over the keys each query actually reads
(window ≤128 plus ≤1024 c4 or pos/128 c128). For TP the count is per kernel head.

| config | data | 1 proj | 2 idx+comp | 3 attn | 4 O-proj | total |
|---|---|---|---|---|---|---|
| L10 c4, tp1, 1×16K | real | 2.14 | 1.57 | 3.92 | 3.61 | 11.24 |
| | urand | 2.14 | 1.57 | 3.91 | 3.61 | 11.23 |
| | zero | 1.83 | 1.56 | 3.07 | 2.79 | 9.24 |
| L11 c128, tp1, 1×16K | real | 2.17 | 0.21 | 1.33 | 3.71 | 7.42 |
| | urand | 2.16 | 0.21 | 1.28 | 3.70 | 7.35 |
| | zero | 1.83 | 0.16 | 1.00 | 2.79 | 5.78 |
| L10 c4, tp8 rank 0, 8×16K | real | 3.98 | 11.56 | 22.29 | 3.48 | 41.32 |
| | urand | 3.98 | 11.55 | 22.30 | 3.49 | 41.31 |
| | zero | 3.37 | 12.55 | 20.15 | 2.89 | 38.96 |
| L11 c128, tp8 rank 0, 8×16K | real | 4.00 | 1.47 | 9.11 | 3.53 | 18.10 |
| | urand | 3.99 | 1.47 | 8.98 | 3.54 | 17.97 |
| | zero | 3.37 | 1.21 | 8.11 | 2.89 | 15.58 |

| config | GFLOP: 1 / 2 / 3 (useful, kernel) / 4 | TF/s (real) 1 / 2 / 3 kernel / 4 |
|---|---|---|
| L10 tp1 | 3780 / 1544 / 4396, 4396 / 6047 | 1767 / 981 / 1122 / 1675 |
| L11 tp1 | 3780 / 241 / 820, 820 / 6047 | 1744 / 1150 / 618 / 1629 |
| L10 tp8 | 7147 / 12352 / 4396, 17583 / 6047 | 1795 / 1068 / 789 / 1738 |
| L11 tp8 | 7147 / 1924 / 820, 3282 / 6047 | 1789 / 1312 / 360 / 1711 |

The B200 here runs at its default power limit with no cap. The zero runs are faster in the GEMM stages
even here, which is the usual lower-power effect of zero data. Check clocks before reading more into it.

### Live indexer on zero input (why replay is needed)
With zero weights and zero input, every logit is 0. The top-k then returns the tie order: for the last
row of a 16K prompt that is every 4th compressed index, {0, 4, 8, …, 4092}. The real-data choice for
the same row starts {9, 10, 12, 18, 19, 24, …}, and the two sets overlap by only 25%. None of the rows
that choose (rows past position 4096) have the same set as with real data. Rows with 1024 or fewer
candidates take all of them in every mode. With replay, the attention reads exactly the recorded
positions in every mode.

## Data-dependent work in the attention path
- **Indexer top-k** (`topk_transform_paged_v2`, radix select): the histogram passes are fixed, but the
  tie resolution depends on the values. All-zero logits take the dedicated "zero-bin ties" path. Many
  equal non-zero values trigger `refine_ties`, an extra rescan. The output order is not deterministic.
  The kernel's work cannot be made data-independent without changing it, so the effect was measured
  instead. Stage 2 is within 1% between zero and real at tp1 (1.56 vs 1.57 ms). At TP8 it is 8.5%
  slower on zero (12.55 vs 11.56 ms over 8 prompts). The cause is plausibly the tie path, but that is
  not isolated. Replay makes the choice itself data-independent.
- **Rows with ≤1024 compressed candidates** (positions <4096 for c4): SGLang skips their logits (DeepGEMM
  gets an empty range) and emits 0..n-1. This depends on position only, not on data.
- **Sparse attention**: `topk_length` is position-based. Entries of -1 are skipped, and which entries
  are -1 comes only from the indices, which are replayed. The order of the indices changes the float
  result slightly (accumulation order) but not the work.
- **FP8 activation quant / RMSNorm / softmax** on zeros: amax is floored (1e-10 or 1e-4) and the RMSNorm
  eps keeps it finite. No NaN appeared in any mode (checked on the outputs). The work does not depend
  on the data.
- **TP head padding**: SGLang's `new_empty` pad would carry stale data that differs between runs. Here
  the pad is zero-filled once (see above).
- Nothing else branches on values: the compressor softmax, compression plans, metadata and the
  dequant gather are all position-driven.

## Files
- `v4attn.py`: the module plus `load_attn_weights`.
- `ref_torch.py`: the torch port of the reference attention.
- `check_numerics.py LAYER T [tp...]`: numerics, indexer agreement and the TP-sum check.
- `bench.py LAYER [--tp 8 --nprompts 8]`: timing for each sub-stage, FLOPs, and the zero-input indexer demo.
- `smoke.py`: a quick forward run.
- `run_validation.sbatch`: the job that produced `results/val_25719.{log,jsonl}`.
- Not verified: Hopper / SM120 paths, layers with ratio 0, prompts that are not multiples of 4 / 128
  (they should work, since SGLang's planners handle remainders, but were not tested), and the paged
  indexer path (batch > 1 in one forward, used when `max_forward_tokens` > 16384).
