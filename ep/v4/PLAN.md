# v4: production-like DeepSeek-V4-Pro prefill under the 1000 W cap (steps A+B+C), 2026-11-26

Goal: EP8 (DP attention) vs TP8 on 8x B200 (Lor VM), with V4's real attention, projections, shared expert, router,
production MoE kernels, real V4-Pro weights for every layer, and real activations / routing / indexer choices captured
from real prompts. Measure slowdown R = T(data) / T(zero) and absolute pass time.

## Stack
SGLang 0.5.23 wheels (`pip install sglang==0.5.23`: torch 2.14.1, sgl-deep-gemm 0.2.3.post2 (DeepGEMM incl. Mega MoE,
mqa_logits), sgl-deep-ep 0.1.2.post1 (ElasticBuffer), sgl-flash-mla 1.0.0, flashinfer 0.7.2, tilelang 0.1.12).
Cayenne copy: /scratch/garv901/scenhunt/sgl. Production kernels are taken from sglang/srt/models/deepseek_v4*.py.

## Batch
8 GPUs x 16384 tokens = 131072 tokens/pass = 8 real prompts x 16384 tokens, prefill from position 0.
(16K, not 4K: at 4K the ratio-4 indexer has only 1024 compressed tokens to choose from, so top-1024 keeps all of them and
the indexer prunes nothing. At 16K it keeps 1024 of up to 4096.)
EP8/DP8: rank r owns prompt r. TP8: every rank processes all 8 prompts with 1/8 of the heads / columns.

## Trace (from the capture, on the VM at /work/trace/)
meta.json: {"seq_len": 16384, "n_seqs": 8, "tokens": 131072, "source": ..., "compress_ratios": [...], "n_hash_layers": 3}
token_ids.pt: (131072,) int32
L{l:02d}.pt (l = 0..60), dict of CPU tensors, token order = prompt-major (prompt p tokens at p*16384..p*16384+16383):
  attn_in  (131072, 7168) bf16   input x of Attention.forward (after hc_pre and attn_norm)
  moe_in   (131072, 7168) bf16   input x of MoE.forward (after hc_pre and ffn_norm)
  topk_idx (131072, 6) int32     routed experts chosen by the gate (hash layers: tid2eid)
  topk_w   (131072, 6) float32   routing weights (after normalisation and route_scale)
  idx_topk (131072, 1024) int32  indexer choice (compressed-token index within its prompt), only for compress_ratio 4 layers;
                                 -1 where fewer than 1024 are valid

## Zero-data rule (user, 2026-11-26)
Zero data must not change WHICH work runs. Every data-dependent choice is replayed from the trace in every data mode
(real, urand, zero): MoE top-k (and hash routing), indexer top-k. The router / indexer kernels still run on the mode's data
(same cost), but their outputs are replaced by the replayed choice. Each run logs a hash of the per-expert token counts and
of the indexer choice; they must be identical across modes. A separate demo run shows what live routing does on zero data.

## Ownership
- ep/v4/attn/      subagent "attn": V4Attention module (production kernels), validation vs DeepSeek reference.
- ep/v4/capture/   subagent "capture": reference-inference trace capture on the 8x B200 VM; VM env setup.
- ep/v4/moe/, ep/v4/harness.py, ep/v4/run/: main session (MoE paths G1 / Mega MoE / FlashInfer, shared expert, router,
  EP8 vs TP8 integration, runs, analysis).
