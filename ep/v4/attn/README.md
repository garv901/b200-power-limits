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

## Chunked prefill: prefix + extend (for two-batch overlap), 2026-11-26

```python
out_a = att.forward(x[:8192], [16384], idx_topk=rp[:8192], mark=m, chunk=(0, 8192))      # prefix 0
out_b = att.forward(x[8192:], [16384], idx_topk=rp[8192:], mark=m, chunk=(8192, 16384))  # prefix 8192 in the pool
```
- `seq_lens=[L]` is the full prompt (one prompt per rank). `chunk=(s, e)` runs rows s..e-1 as an EXTEND
  with `seq_lens=[e]`, `extend_seq_lens=[e-s]`, `extend_prefix_lens=[s]`, `out_cache_loc` = the prompt's
  slots s..e-1, positions s..e-1. These are the fields `TboForwardBatchPreparer.derive_fields_related_to_seq_len_for_two_chunk`
  (`batch_overlap/two_batch_overlap.py`) builds for the two children of a one-prompt TBO split, and the
  fields the scheduler builds for the next chunk of a chunked prefill. The metadata comes from SGLang's own
  `init_forward_metadata_prefill` (the `_build_forward_metadata` prefill branch). The prefix SWA KV, the
  compressed KV, the indexer K and the compressor state (`kv_score` ring, `CompressorPrefillPlan`) are
  whatever chunk A wrote into the shared pool. There is no copy and no re-implementation.
- `tbo=True` (the default) sets `tbo_parent_token_range=(s, e)`, as `filter_batch` does for TBO children.
  In SGLang this sends the indexer to the **paged** `fp8_paged_mqa_logits` path
  (`indexer.py::_can_use_nonpaged_indexer` rejects TBO children). `tbo=False` is a plain chunked-prefill
  forward, which uses the non-paged `fp8_mqa_logits` when the chunk has ≥ 8192 rows (the one-shot path).
  The numerics are identical; only stage 2 timing differs (below).
- Chunks of one layer must run in order (A, then B), with no other forward of the same ratio in between.
  The pool is shared by every layer of that ratio. The harness order (A then B of layer l, then layer l+1)
  is fine. `_SHARED_RT` holds one pool per (ratio, kernel heads, seq_lens), shared by the one-shot and
  chunk metadata. `_SHARED_META` is keyed by chunk and tbo too, and each entry has its own backend
  object (as `TboAttnBackend` keeps one child backend per micro-batch).
- `idx_topk` holds the rows of the chunk. Each value is a compressed index within the prompt, as before,
  so `rp[s:e]` of the one-shot trace is the replay input for chunk (s, e).
- Nothing is approximated beyond the one-shot module. Fields that are not used on this path (CP, hisparse,
  CUDA-graph prefill, spec decode) are left at their defaults. The run is TP1 only (the TP path is
  unchanged but was not tested with chunks).

### Validation: 1× B200 Lor VM sbx_01M8DFXG1MBSEWSW392V18BMWN, driver 620.70.06, 1000 W (cayenne had no 1-GPU slot for ~3 h); real weights
`check_chunk.py LAYER` gives the numerics and the timing. The raw outputs are in `results/chunk_vm_run2/`
(final run) and `results/chunk_vm_run1/` (the same checks without the two controls added later). The
input is x = randn, RMS-normalised, times the layer's real `attn_norm`, T = 16384.

| check | L10 (c4) | L11 (c128) |
|---|---|---|
| A+B vs one-shot, same indexer choice replayed (split 8192, 8190, 8100; tbo and chunked) | **bitwise equal** | **bitwise equal** |
| A+B vs one-shot, each with its live indexer (rel. L2) | 0.0117 | 0 (bitwise) |
| baseline: one-shot vs one-shot rerun, live indexer (rel. L2) | 0.0117 | 0 |
| live indexer, chunk B rows vs one-shot rows 8192.. (8192 rows that choose): identical sets | 100% (Jaccard 1.0) | n/a |
| live indexer, chunk A rows vs one-shot (4093 rows that choose): identical sets | 100% | n/a |
| A+B vs DeepSeek reference (`ref_torch.py`), live (one-shot: same) | 0.1437 (0.1437) | 0.0370 (0.0370) |
| negative control: chunk A on another prefix (shuffled rows), then B: B rel. err | 0.55 (rows 8192..8319: 0.66) | 0.076 (rows 8192..8319: 0.52) |
| stale-pool control: pool filled by a one-shot on other data, then A, B (splits 8192/8190/8100) | bitwise equal | bitwise equal |
| zero weights + zero x, live and replayed, tbo and chunked: NaN | none | none |

How to read the table:
- The live-indexer gap on c4 is not chunking error. The top-k sets are identical, but the kernel's output
  order is not deterministic: only 25% of rows have the same order in two one-shot runs, and the order
  changes the FlashMLA accumulation. Two one-shot runs differ by the same 1.17%. With the order fixed
  (replay), chunked = one-shot bit for bit.
- Splits 8190 (not a multiple of 4) and 8100 (not a multiple of 128) leave a partial compression window
  in the compressor state at the boundary. Bitwise equality there checks the state carry-over. On c128
  every row past 8192 reads compressed token 63, which straddles split 8100. The stale-pool control
  shows that B reads only what A wrote, not leftovers from an earlier one-shot of the same x. The
  negative control shows that B really depends on the prefix: the first 128 rows of B (window across
  the boundary) move most.

### Timing, ms per layer (one B200, no cap, 2 s loops, A then B back to back, one-shot real choice replayed)
Stages: 1 proj, 2 indexer + compressor, 3 sparse attention, 4 O-proj.

| layer, data | forward | 1 | 2 | 3 | 4 | total | ÷ one-shot |
|---|---|---|---|---|---|---|---|
| L10 c4, real | one-shot | 2.20 | 1.68 | 4.13 | 3.80 | 11.81 | |
| | TBO A / B | 1.12 / 1.12 | 0.93 / 1.12 | 1.85 / 2.27 | 1.92 / 1.92 | 5.82 / 6.43 | |
| | TBO A+B | 2.23 | 2.05 | 4.12 | 3.85 | 12.25 | 1.037 |
| | chunked A+B | 2.23 | 1.76 | 4.11 | 3.84 | 11.94 | 1.011 |
| L10 c4, zero | one-shot | 1.83 | 1.63 | 3.08 | 2.80 | 9.35 | |
| | TBO A / B | 0.94 / 0.94 | 0.78 / 1.17 | 1.40 / 1.72 | 1.44 / 1.44 | 4.56 / 5.27 | |
| | TBO A+B | 1.87 | 1.96 | 3.12 | 2.89 | 9.84 | 1.052 |
| | chunked A+B | 1.87 | 1.72 | 3.12 | 2.89 | 9.60 | 1.026 |
| L11 c128, real | one-shot | 2.26 | 0.22 | 1.38 | 3.95 | 7.81 | |
| | TBO A / B | 1.14 / 1.14 | 0.12 / 0.12 | 0.66 / 0.72 | 1.99 / 1.98 | 3.90 / 3.96 | |
| | TBO A+B (chunked: 7.90) | 2.28 | 0.23 | 1.38 | 3.97 | 7.87 | 1.008 |
| L11 c128, zero | one-shot | 1.83 | 0.16 | 1.01 | 2.80 | 5.80 | |
| | TBO A / B | 0.94 / 0.94 | 0.09 / 0.09 | 0.49 / 0.53 | 1.44 / 1.44 | 2.96 / 3.00 | |
| | TBO A+B (chunked: 5.96) | 1.87 | 0.17 | 1.02 | 2.88 | 5.96 | 1.027 |

- B is the heavier half on c4 (stage 2: B's rows score 2048–4096 prefix + new compressed tokens; stage 3:
  more rows reach the 1024 top-k). On c128, B's stage 3 is about 9% longer (more compressed tokens per row).
- On c4 the TBO path's stage 2 costs 0.29 ms more than plain chunks (real data). The paged indexer is
  slower than the non-paged one SGLang uses for an un-split ≥ 8192-row prefill. This is real SGLang TBO
  behaviour, so `tbo=True` stays the default.
- Run 1 (`results/chunk_vm_run1/`) matches within 0.03 ms per stage.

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
- `check_chunk.py LAYER [--split 8192] [--extra-splits 8190,8100] [--out f.json]`: chunked-prefill numerics,
  controls and timing (see the chunked-prefill section). `run_chunk.sbatch` runs it on cayenne (it was not
  used: no 1-GPU slot). On a VM: `python3 -m venv` + `pip install sglang==0.5.23`, add the venv `bin` to
  PATH (the JIT needs `ninja`), and put shards 12 and 13 under
  `/scratch/hf/hub/models--deepseek-ai--DeepSeek-V4-Pro/snapshots/<rev>/`.
- `run_validation.sbatch`: the job that produced `results/val_25719.{log,jsonl}`.
- Not verified: Hopper / SM120 paths, layers with ratio 0, prompts that are not multiples of 4 / 128
  (they should work, since SGLang's planners handle remainders, but were not tested), and the paged
  indexer path (batch > 1 in one forward, used when `max_forward_tokens` > 16384).
