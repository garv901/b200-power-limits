# V4-Pro prefill trace capture (8x B200 Lor VM), 2026-11-26/27

Real DeepSeek-V4-Pro prefill trace for the EP8 vs TP8 power-cap harness (format: `../PLAN.md` "Trace").

## Where things are (VM `sbx_01M8D1DJE3N9MW4BC2269A51A8`, name v4trace-8xb200, still running)

| path | what |
|---|---|
| `/work/trace/L00.pt .. L60.pt` | per-layer dicts, 131072 tokens prompt-major (245.7 GB total; 3.76 GB ratio-128 layers, 4.30 GB ratio-4 layers) |
| `/work/trace/meta.json`, `token_ids.pt`, `prompts.json` | metadata (copy in `results/meta.json`), (131072,) int32 tokens, prompt sources |
| `/work/trace/preds_top1.pt`, `sanity.json`, `capture_log_p*.txt` | (8,16383) top-1 predictions, check_trace output (copy in `results/`), logs |
| `/dev/shm/hf/` | raw HF checkpoint deepseek-ai/DeepSeek-V4-Pro @ b5968e9 (64 shards + index + config + tokenizer, 806 GiB, in RAM, kept for the harness) |
| `/work/refvenv` | DeepSeek reference inference env |
| `/work/sglvenv` | production stack for the harness |
| `/work/ref/inference` | unmodified reference `inference/` from the HF repo; `/work/capture/` = the scripts of this dir |

VM facts (observed): 8x B200 at 1000 W, 183 GB each, driver 620.70.06, image nvidia/cuda:13.1.0-devel-ubuntu24.04, 32 cores
visible, 1.79 TB RAM visible (1 TiB requested). **Disk is capped at 512 GB** (overlay size=512G; disk_gib 3200 was ignored),
so the checkpoint lives in `/dev/shm` (RAM). Free after capture: `/` 246 GB free (267 GB used), `/dev/shm` 1.2 TB free
(806 GiB used; it counts as memory). HF download ran at ~220 MB/s regardless of parallelism (66 min for 865 GB).

## Environments

- `/work/refvenv` (uv, Python 3.12.3): torch 2.10.0+cu130, transformers 5.24.1, safetensors 0.8.0, tilelang 0.1.8,
  apache-tvm-ffi 0.1.8.post2 (pinned: the newest 0.1.x breaks `import tilelang` 0.1.8 with
  "attribute '__dict__' of 'type' objects is not writable"), fast-hadamard-transform from git e7706fa (built with sm_100),
  nvidia-nccl-cu13 2.28.9. Full list: `results/refvenv.freeze.txt`. `kernel_smoke.py` checks every tilelang kernel on B200.
- `/work/sglvenv` (`python3 -m venv` + `pip install sglang==0.5.23`, Python 3.12.3): sglang 0.5.23, torch 2.14.1,
  sgl-deep-gemm 0.2.3.post2, sgl-deep-ep 0.1.2.post1, sgl-flash-mla 1.0.0, flashinfer-python 0.7.2, tilelang 0.1.12,
  sglang-kernel 0.4.10, flash-attn-4 4.0.0b41. `python -c "import sglang, deep_gemm, deep_ep, flash_mla, flashinfer"`
  works (import only; no kernel run from this env yet). Full list: `results/sglvenv.freeze.txt`.

Gotcha: with `uv pip install --index-url <cu130> --extra-index-url <pypi>` uv takes torch from the *extra* index (pypi
cu128 build), which then breaks CUDA 13.1 extension builds; use `torch==X+cu130` with `--index-strategy unsafe-best-match`.

## Prompts (`make_prompts.py`, `prompts/`)

Each prompt = `[BOS] + tokenizer.encode(doc, add_special_tokens=False)[:16383]` from character 0 of the document, V4
tokenizer, no chat template, plain prefill with positions 0..16383. Token ids: `prompts/token_ids.pt` (= `/work/trace/token_ids.pt`).

| p | source | doc tokens | top-1 acc | NLL |
|---|---|---|---|---|
| 0 | PG-19 test row 18: Jennie Gerhardt (Dreiser, 1911) | 173304 | 0.973 | 0.088 |
| 1 | PG-19 test row 43: The Wonders of Instinct (Fabre, 1918) | 119429 | 0.938 | 0.221 |
| 2 | PG-19 test row 65: The Growth of the English Constitution (Freeman, 1873) | 82871 | 0.760 | 0.880 |
| 3 | PG-19 test row 49: The Leavenworth Case (Green, 1878) | 148693 | 0.890 | 0.374 |
| 4 | CPython v3.13.0 Objects/unicodeobject.c | 132336 | 0.945 | 0.204 |
| 5 | Linux v6.12 mm/page_alloc.c | 61320 | 0.983 | 0.052 |
| 6 | RFC 9110 (HTTP Semantics), rfc-editor .txt | 118270 | 0.995 | 0.018 |
| 7 | RFC 9000 (QUIC), rfc-editor .txt | 93463 | 0.994 | 0.023 |

PG-19 = emozilla/pg19 `data/test-00000-of-00001-29a571947c0b5ccc.parquet`. URLs, sha256 of each text and approximate end
offsets are in `prompts/prompts.json`. Mean top-1 = 0.935: the model runs correctly. Caveat: these are public texts
the model has very likely memorised (NLL 0.02 on the RFCs), so routing / indexer choices are those of familiar text.

## Capture method (`capture.py`)

Reference code is unmodified (md5 of `/work/ref/inference/*.py` equals the HF repo files; diff is empty); everything is done with forward hooks, so there is no
patch. `torchrun --nproc-per-node 8`, the reference's model parallel 8 (TP attention/head, 48 experts per rank,
all-reduce). One prompt per forward (bsz 1, start_pos 0, 16384 tokens); activations are replicated after each all-reduce,
so rank `l % 8` saves layer l. Weights: loaded from the raw HF shards in `/dev/shm/hf`, converted per rank on the fly by
`convert_stream.convert_shard_rank`, which is bit-identical to the reference `convert.py --n-experts 384
--model-parallel 8` (no `--expert-dtype`: experts stay fp4; tested on shard 00012, all 8 ranks, cayenne CPU). All 20062
model tensors per rank loaded, none missing, none unused.

Stored per layer (CPU tensors, `torch.load(f)` gives a dict):
- `attn_in` (131072, 7168) bf16: input x of `Attention.forward` (after hc_pre + attn_norm).
- `moe_in` (131072, 7168) bf16: input x of `MoE.forward` (after hc_pre + ffn_norm).
- `topk_idx` (131072, 6) int32, `topk_w` (131072, 6) float32: `Gate.forward` (indices, weights). Weights are
  original sqrt-softplus scores gathered at the indices, divided by their sum, times route_scale 2.5 (rows sum to 2.5).
  Layers 0-2: indices = `tid2eid[token]`.
- `idx_topk` (131072, 1024) int32, only ratio-4 layers (2, 4, ..., 60): `Indexer.forward` output with the offset
  removed (`out - 16384` where `out != -1`, else -1), i.e. `index_score.topk(1024)` indices over the compressed
  positions of the same prompt (0..4095), in the order torch.topk returns them (descending score), -1 where the position
  is >= (t+1)//4 (not yet causal). The 128 sliding-window indices are NOT included. Valid entries per token =
  min(1024, (t+1)//4) (asserted).

```python
import torch, json
meta = json.load(open('/work/trace/meta.json'))
d = torch.load('/work/trace/L30.pt')            # ~4.3 GB, 2.1 s measured (page cache)
x = d['attn_in'][p*16384:(p+1)*16384]           # prompt p
```

## Sanity (`check_trace.py`, full table `results/sanity.json`)

All asserts pass: shapes/dtypes, all values finite, hash-layer routing is a function of the token id, topk_w rows sum
to 2.500, idx_topk valid counts / causality / no duplicates / valid-first ordering.
- EP8 routing balance (token-expert pairs per GPU, experts 48r..48r+47, all 131072 tokens): max/mean 1.11-1.57,
  mean 1.27 over score layers 3-60 (worst layer 22: 1.571, layer 20: 1.536); hash layers 0-2: 1.21, 1.13, 1.15.
  Hottest expert vs mean: 3.8x-26x; up to 11 experts unused in a layer.
- Indexer: 75 % of tokens have more than 1024 candidates (t >= 4096), so it prunes; mean valid entries 895.9 per token;
  for pruned tokens 49-61 % of the picks fall in the most recent 1024 compressed positions (the rest further back).
- RMS: attn_in 0.026-0.13 (it is RMS-normed then scaled by attn_norm weights), moe_in grows 0.12 (L0) to 0.58 (L57).
- Timing: weight load 36-41 s, forward 16.4 s per 16K prompt (first prompt 107 s incl. tilelang JIT), save 7 s per prompt,
  merge 70 s; peak GPU memory 121.5 GiB per rank.

## Cost

VM up since 2026-11-26 23:02:47 UTC. Rate ~$59.7/h (8 x $6.25 B200 + 64 vCPU + 1 TiB memory). At 00:45 UTC
(1.7 h) about $100, mostly the 66 min checkpoint download. The VM was shared with the main session's harness tests
during the download.

## Files here

`make_prompts.py` (cayenne CPU), `vm_setup.sh` (base / refenv / sglenv), `download_hf.py` (HF -> /dev/shm/hf),
`convert_stream.py` + `convert_ranks.py` (convert.py-equivalent conversion), `capture.py`, `run_capture.sh`,
`check_trace.py`, `kernel_smoke.py`, `cputest/` (pure-torch stand-ins for kernel.py and fast_hadamard_transform, used to
test capture.py end to end on CPU with a tiny random model, 2 gloo ranks).
