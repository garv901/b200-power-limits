"""DeepSeek-V4-Pro attention sub-block for prefill, built from the kernels SGLang 0.5.23 runs on SM100.

One V4Attention = MQALayer.forward (sglang/srt/models/deepseek_v4.py) on the default CUDA / SM100 / V4
(not V4.1) prefill path, with SGLang's own attention backend (DeepseekV4AttnBackend) and KV pool
(DeepSeekV4TokenToKVPool) objects underneath, so the metadata, compressor, indexer, KV-cache layout
and sparse-prefill code is SGLang's, not a re-implementation. See README.md for the kernel list.

    att = V4Attention(layer_id, weights, tp_rank=0, tp_size=1, data='real'|'urand'|'zero')
    out = att.forward(x, seq_lens, idx_topk=None, mark=None)    # (T, 7168) bf16; partial sum if tp_size > 1
    att.last_idx_topk                                             # (T, 1024) int32 indexer choice
    # chunked prefill / TBO split of one prompt (prefix + extend; see README "Chunked prefill"):
    oa = att.forward(x[:s], [L], idx_topk=rp[:s], chunk=(0, s))   # then, same layer, next:
    ob = att.forward(x[s:], [L], idx_topk=rp[s:], chunk=(s, L))   # tbo=True (default): TBO-child metadata
"""
from __future__ import annotations

import json
import math
import os
from types import SimpleNamespace
from typing import Callable, Dict, List, Optional

import torch

# ---------------------------------------------------------------------------------------------
# model constants (DeepSeek-V4-Pro config.json)
DIM = 7168
N_HEADS = 128
HEAD_DIM = 512
ROPE_DIM = 64
Q_LORA = 1536
O_GROUPS = 16
O_LORA = 1024
WINDOW = 128
IDX_HEADS = 64
IDX_HEAD_DIM = 128
IDX_TOPK = 1024
EPS = 1e-6
ROPE_THETA = 10000.0
COMPRESS_ROPE_THETA = 160000.0
ROPE_FACTOR = 16.0
ORIGINAL_SEQ_LEN = 65536
BETA_FAST, BETA_SLOW = 32, 1
PAGE = 256  # SGLang hard-codes page_size 256 for DSV4
# compress_ratios from config.json (61 layers + MTP layer)
COMPRESS_RATIOS = [128, 128] + [4, 128] * 29 + [4, 0]
assert len(COMPRESS_RATIOS) == 62
MAX_FORWARD_TOKENS = 16384  # SGLang B200 default chunked_prefill_size

_HF_SNAPSHOT = "/scratch/hf/hub/models--deepseek-ai--DeepSeek-V4-Pro/snapshots"


# ---------------------------------------------------------------------------------------------
# weights
def _find_index(path: str) -> str:
    if path is None:
        snaps = sorted(os.listdir(_HF_SNAPSHOT))
        path = os.path.join(_HF_SNAPSHOT, snaps[-1])
    if os.path.isdir(path):
        path = os.path.join(path, "model.safetensors.index.json")
    return path


def load_attn_weights(shard_dir_or_index: Optional[str], layer_id: int) -> Dict[str, torch.Tensor]:
    """Read every 'layers.{l}.attn.*' tensor (CPU) from the one safetensors shard that holds it."""
    from safetensors import safe_open

    index = _find_index(shard_dir_or_index)
    root = os.path.dirname(index)
    wmap = json.load(open(index))["weight_map"]
    prefix = f"layers.{layer_id}.attn."
    names = [k for k in wmap if k.startswith(prefix)]
    out = {}
    for fname in sorted({wmap[k] for k in names}):
        with safe_open(os.path.join(root, fname), "pt") as f:
            for k in names:
                if wmap[k] == fname:
                    out[k] = f.get_tensor(k)
    return out


# Per-tensor statistics of real V4-Pro attention weights (layers 10/11/30), used by data='urand' when
# no real weights are given. fp8 entries: std of the e4m3 codes; scales are drawn as 2^round(log2 s).
_URAND_DEFAULT_STATS: Dict[str, tuple] = {}


def _urand_like(name: str, t: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Random tensor with the shape/dtype of t and t's scale (mean/std of codes or values)."""
    if t.dtype == torch.float8_e4m3fn:
        codes = t.float()
        std = codes.std().item()
        r = torch.randn(t.shape, generator=gen) * std
        return r.clamp(-448, 448).to(torch.float8_e4m3fn)
    if t.dtype == torch.float8_e8m0fnu:
        return t.clone()  # keep valid power-of-two block scales
    tf = t.float()
    mean, std = tf.mean().item(), tf.std().item() if tf.numel() > 1 else 0.0
    return (torch.randn(t.shape, generator=gen) * std + mean).to(t.dtype)


def make_data_weights(weights: Dict[str, torch.Tensor], data: str, seed: int = 0) -> Dict[str, torch.Tensor]:
    if data == "real":
        return weights
    gen = torch.Generator().manual_seed(seed)
    out = {}
    for k, t in weights.items():
        if data == "urand":
            out[k] = _urand_like(k, t, gen)
        elif data == "zero":
            out[k] = t.clone() if t.dtype == torch.float8_e8m0fnu else torch.zeros_like(t)
        else:
            raise ValueError(data)
    return out


# ---------------------------------------------------------------------------------------------
_SGL_READY = False


def _sglang_setup():
    """Publish a default ServerArgs so SGLang's get_exec()/get_parallel() work outside a server."""
    global _SGL_READY
    if _SGL_READY:
        return
    from sglang.srt.runtime_context import get_context, get_parallel

    get_context().override_server_args().install()
    try:
        get_parallel().override(attn_tp_rank=0, attn_tp_size=1, tp_rank=0)
    except Exception:
        pass
    _SGL_READY = True


def _fp8_param(w: torch.Tensor, s: torch.Tensor, device) -> tuple:
    """Checkpoint (e4m3 weight, e8m0 128x128 block scale) -> what Fp8LinearMethod hands DeepGEMM on SM100."""
    from sglang.srt.layers.quantization.fp8_utils import requant_block_scale_ue8m0_for_deepgemm

    w = torch.nn.Parameter(w.to(device).contiguous(), requires_grad=False)
    s = torch.nn.Parameter(s.to(device).float().contiguous(), requires_grad=False)
    requant_block_scale_ue8m0_for_deepgemm(
        w, s, [128, 128], use_deepgemm_runner=True, output_dtype=torch.bfloat16, weight_shape=w.shape
    )
    return w.data, s.data


def _fp8_linear(x: torch.Tensor, ws) -> torch.Tensor:
    from sglang.srt.layers.quantization.fp8_utils import deepgemm_w8a8_block_fp8_linear_with_fallback

    w, s = ws
    return deepgemm_w8a8_block_fp8_linear_with_fallback(x, w, [128, 128], s, act_scale_ue8m0=True)


class _Linear(torch.nn.Module):
    """Stand-in for SGLang's (Replicated|Column|Row)ParallelLinear: returns (out, None) like them."""

    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x):
        return self.fn(x), None


class V4Attention:
    def __init__(
        self,
        layer_id: int,
        weights: Optional[Dict[str, torch.Tensor]],
        tp_rank: int = 0,
        tp_size: int = 1,
        data: str = "real",
        device: str = "cuda",
        compress_ratio: Optional[int] = None,
        max_forward_tokens: int = MAX_FORWARD_TOKENS,
        seed: int = 0,
    ):
        _sglang_setup()
        self.layer_id = layer_id
        self.ratio = COMPRESS_RATIOS[layer_id] if compress_ratio is None else compress_ratio
        assert self.ratio in (4, 128), "only compressed layers (4 / 128) are supported"
        assert N_HEADS % tp_size == 0 and O_GROUPS % tp_size == 0
        self.tp_rank, self.tp_size = tp_rank, tp_size
        self.data = data
        self.device = torch.device(device)
        self.max_forward_tokens = max_forward_tokens
        self.n_local_heads = N_HEADS // tp_size
        self.n_local_groups = O_GROUPS // tp_size
        # MqaAttentionBase._kernel_num_heads: FlashMLA (SM100) keeps 64 or 128 query heads; with
        # attention TP the local heads are padded to 64 (<= 64 local heads) or to 128.
        if tp_size == 1:
            self.kernel_num_heads = self.n_local_heads
        else:
            self.kernel_num_heads = 64 if self.n_local_heads <= 64 else N_HEADS
        self.last_idx_topk: Optional[torch.Tensor] = None
        # with replay, copy the live indexer choice before the replay overwrites it (one 4 MB/1K-token copy)
        self.keep_live_choice = True
        self._meta_cache: Dict[tuple, list] = {}
        self._q_pad: Optional[torch.Tensor] = None

        pre = f"layers.{layer_id}.attn."
        W = {k[len(pre):] if k.startswith(pre) else k: v for k, v in weights.items()}
        W = make_data_weights(W, data, seed=seed + layer_id)
        self._build(W)

    # ---------------------------------------------------------------- weights / modules
    def _build(self, W):
        from sglang.srt.layers.layernorm import RMSNorm
        from sglang.kernels.ops.attention.dsv4.rope import precompute_freqs_cis
        from sglang.srt.layers.attention.dsv4.compressor import Compressor
        from sglang.srt.layers.attention.dsv4.indexer import C4Indexer

        dev = self.device
        r, tp = self.tp_rank, self.tp_size
        H, G = self.n_local_heads, self.n_local_groups

        # wqkv_a: SGLANG_OPT_FUSE_WQA_WKV (default on) fuses wq_a and wkv rows into one FP8 GEMM
        self.wqkv_a = _fp8_param(
            torch.cat([W["wq_a.weight"], W["wkv.weight"]], 0),
            torch.cat([W["wq_a.scale"], W["wkv.scale"]], 0),
            dev,
        )
        self.q_norm = RMSNorm(Q_LORA, eps=EPS).to(dev, torch.bfloat16)  # model default dtype is bf16
        self.q_norm.weight.data.copy_(W["q_norm.weight"].to(dev))
        self.kv_norm_weight = W["kv_norm.weight"].to(dev).to(torch.bfloat16).contiguous()
        # wq_b: column parallel over heads
        rows = slice(r * H * HEAD_DIM, (r + 1) * H * HEAD_DIM)
        srows = slice(r * H * HEAD_DIM // 128, (r + 1) * H * HEAD_DIM // 128)
        self.wq_b = _fp8_param(W["wq_b.weight"][rows], W["wq_b.scale"][srows], dev)
        # attn_sink: local heads, zero padded to the kernel's head count (MqaAttentionBase._local_attn_sink)
        sink = torch.zeros(self.kernel_num_heads, dtype=torch.float32)
        sink[:H] = W["attn_sink"][r * H : (r + 1) * H].float()
        self.attn_sink = sink.to(dev)
        # wo_a: column parallel over O groups; FP8 kept with fp32 128x128 scales (format_ue8m0, DeepGEMM fp8_einsum)
        rows = slice(r * G * O_LORA, (r + 1) * G * O_LORA)
        srows = slice(r * G * O_LORA // 128, (r + 1) * G * O_LORA // 128)
        self.wo_a_w = W["wo_a.weight"][rows].to(dev).contiguous()
        # DeepseekV4ForCausalLM._setup_fp8_wo_a_scales: DeepGEMM-required (UE8M0, per-row) scale layout
        from deep_gemm import transform_sf_into_required_layout

        raw = W["wo_a.scale"][srows].float().to(dev).view(G, O_LORA // 128, -1)
        self.wo_a_s = transform_sf_into_required_layout(
            raw, mn=O_LORA, k=self.wo_a_w.shape[1], recipe=(1, 128, 128), num_groups=G, is_sfa=False
        )
        # wo_b: row parallel (input columns = this rank's groups)
        cols = slice(r * G * O_LORA, (r + 1) * G * O_LORA)
        scols = slice(r * G * O_LORA // 128, (r + 1) * G * O_LORA // 128)
        self.wo_b = _fp8_param(W["wo_b.weight"][:, cols], W["wo_b.scale"][:, scols], dev)

        # RoPE: C4 / C128 layers use YaRN with compress_rope_theta for Q, the SWA branch and compressed KV
        self.freqs_cis = precompute_freqs_cis(
            dim=ROPE_DIM, seqlen=2 * ORIGINAL_SEQ_LEN, original_seq_len=ORIGINAL_SEQ_LEN,
            base=COMPRESS_ROPE_THETA, factor=ROPE_FACTOR, beta_fast=BETA_FAST, beta_slow=BETA_SLOW,
        ).to(dev)

        cfg = SimpleNamespace(
            hidden_size=DIM, qk_rope_head_dim=ROPE_DIM, rms_norm_eps=EPS, index_n_heads=IDX_HEADS,
            index_head_dim=IDX_HEAD_DIM, index_topk=IDX_TOPK, q_lora_rank=Q_LORA,
        )
        # core compressor (layer-local id 0 in this module's private KV pool)
        self.compressor = self._make_compressor(Compressor, cfg, W, "compressor.", self.ratio, HEAD_DIM, False)
        self.indexer = None
        if self.ratio == 4:
            idx = C4Indexer.__new__(C4Indexer)
            torch.nn.Module.__init__(idx)
            idx.layer_id = 0
            idx.dim, idx.n_heads, idx.head_dim = DIM, IDX_HEADS, IDX_HEAD_DIM
            idx.rope_head_dim, idx.index_topk, idx.q_lora_rank = ROPE_DIM, IDX_TOPK, Q_LORA
            idx.softmax_scale = IDX_HEAD_DIM**-0.5
            # SGLang keeps the indexer replicated (n_local_heads = n_heads) under attention TP
            idx.n_local_heads = IDX_HEADS
            idx.use_fp4_indexer = False  # --enable-deepseek-v4-fp4-indexer defaults to False
            iq = _fp8_param(W["indexer.wq_b.weight"], W["indexer.wq_b.scale"], dev)
            idx.wq_b = _Linear(lambda x, iq=iq: _fp8_linear(x, iq))
            wp = W["indexer.weights_proj.weight"].to(dev).to(torch.bfloat16).contiguous()
            idx.weights_proj = _Linear(lambda x, wp=wp: torch.nn.functional.linear(x, wp))
            idx.compressor = self._make_compressor(Compressor, cfg, W, "indexer.compressor.", 4, IDX_HEAD_DIM, True)
            idx.rotary_emb = None
            idx.freqs_cis = self.freqs_cis
            idx.weight_scale = idx.softmax_scale * IDX_HEADS**-0.5
            idx.alt_streams = None
            self.indexer = idx

    def _make_compressor(self, Compressor, cfg, W, p, ratio, head_dim, rotate):
        c = Compressor(cfg, layer_id=0, is_in_indexer=rotate, freqs_cis=self.freqs_cis, compress_ratio=ratio,
                       head_dim=head_dim, rotate=rotate, prefix=p)
        c = c.to(self.device)
        c.freqs_cis = self.freqs_cis
        # wkv_gate = cat([wkv, wgate]) (DeepseekV4ForCausalLM.load_weights)
        c.wkv_gate.weight.data.copy_(torch.cat([W[p + "wkv.weight"], W[p + "wgate.weight"]], 0).to(self.device))
        c.load_ape_weight(c.ape, W[p + "ape"].float().to(self.device))  # applies the overlap ape hotfix
        c.norm.weight.data.copy_(W[p + "norm.weight"].float().to(self.device))
        return c

    # ---------------------------------------------------------------- SGLang pool / backend / metadata
    def _make_runtime(self, seq_lens: List[int]):
        """A private DeepSeekV4TokenToKVPool + DeepseekV4AttnBackend sized for these prompts.

        Locations: page 0 is reserved (as SGLang's paged allocator does); request b's tokens sit on
        consecutive pages starting at a page boundary; the full->SWA mapping is the identity (every
        prefill token gets an SWA slot, as in SGLang before the window is released)."""
        from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
        from sglang.srt.layers.attention.deepseek_v4_backend import DeepseekV4AttnBackend
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        dev = self.device
        B = len(seq_lens)
        starts, cur = [], PAGE
        for L in seq_lens:
            starts.append(cur)
            cur += (L + PAGE - 1) // PAGE * PAGE
        full_size = cur + PAGE
        max_len = (max(seq_lens) + PAGE - 1) // PAGE * PAGE
        pool = DeepSeekV4TokenToKVPool(
            max_num_reqs=B, swa_size=full_size, c4_size=full_size // 4 + PAGE, c128_size=full_size // 128 + PAGE,
            c4_state_pool_size=(full_size // PAGE + 2) * 8, c128_state_pool_size=(B + 1) * 128,
            page_size=PAGE, swa_page_size=PAGE, dtype=torch.float8_e4m3fn,
            c4_state_dtype=torch.float32, c128_state_dtype=torch.float32,
            qk_nope_head_dim=HEAD_DIM - ROPE_DIM, qk_rope_head_dim=ROPE_DIM, indexer_head_dim=IDX_HEAD_DIM,
            layer_num=1, device=str(dev), enable_memory_saver=False, compression_ratios=[self.ratio],
            sliding_window=WINDOW, num_req_slots=B + 1,
        )
        pool.register_mapping(torch.arange(full_size + PAGE, dtype=torch.int64, device=dev))
        req_to_token = torch.zeros((B + 1, max_len), dtype=torch.int32, device=dev)
        locs = []
        for b, (s, L) in enumerate(zip(starts, seq_lens)):
            req_to_token[b, :L] = torch.arange(s, s + L, dtype=torch.int32, device=dev)
            locs.append(torch.arange(s, s + L, dtype=torch.int64, device=dev))
        mr = SimpleNamespace(
            device=str(dev),
            model_config=SimpleNamespace(
                context_len=1 << 20, head_dim=HEAD_DIM, v_head_dim=HEAD_DIM,
                hf_text_config=SimpleNamespace(model_type="deepseek_v4", index_topk=IDX_TOPK),
            ),
            page_size=PAGE,
            req_to_token_pool=SimpleNamespace(req_to_token=req_to_token),
            token_to_kv_pool=pool,
            hisparse_coordinator=None,
            spec_algorithm=SpeculativeAlgorithm.from_string(None)
            if hasattr(SpeculativeAlgorithm, "from_string") else SpeculativeAlgorithm.NONE,
            is_draft_worker=False,
        )
        # one pool (KV, compressed KV, indexer K, compressor state) per prompt set; every backend (one per
        # forward / chunk, as TboAttnBackend keeps one child backend per micro-batch) reads and writes it
        return SimpleNamespace(pool=pool, mr=mr, locs=torch.cat(locs),
                               make_backend=lambda: DeepseekV4AttnBackend(mr))

    # one runtime (pool) per (ratio, kernel heads, prompts), shared by the one-shot forward and all chunks
    _SHARED_RT: Dict[tuple, SimpleNamespace] = {}

    def _runtime(self, seq_lens: List[int]):
        key = (self.ratio, self.kernel_num_heads, tuple(seq_lens))
        if key not in V4Attention._SHARED_RT:
            V4Attention._SHARED_RT[key] = self._make_runtime(list(seq_lens))
        return V4Attention._SHARED_RT[key]

    def _make_meta(self, seq_lens: List[int], chunk: Optional[tuple] = None, tbo: bool = False):
        """Metadata of one SGLang prefill forward over `seq_lens` (full lengths).

        chunk=(s, e) (single prompt only): an EXTEND forward of tokens s..e-1 with s tokens of prefix already
        in the pool, i.e. seq_lens=[e], extend_seq_lens=[e-s], extend_prefix_lens=[s], out_cache_loc = the
        prompt's slots s..e-1, positions s..e-1: what ScheduleBatch builds for the next chunk of a chunked
        prefill, and what TboForwardBatchPreparer.derive_fields_related_to_seq_len_for_two_chunk builds for
        the two children of a one-prompt TBO split (child_a: seq_lens=[s_split], child_b: prefix s_split).
        tbo=True also sets tbo_parent_token_range like filter_batch does, which (indexer.py
        _can_use_nonpaged_indexer) sends the indexer to the paged fp8_paged_mqa_logits path."""
        from sglang.srt.model_executor.forward_batch_info import ForwardMode

        rt = self._runtime(seq_lens)
        pool, be = rt.pool, rt.make_backend()
        dev = self.device
        if chunk is None:
            full, ext, prefix = list(seq_lens), list(seq_lens), [0] * len(seq_lens)
            out_cache_loc = rt.locs
        else:
            assert len(seq_lens) == 1, "chunked forward: one prompt per rank"
            s, e = chunk
            assert 0 <= s < e <= seq_lens[0]
            full, ext, prefix = [e], [e - s], [s]
            out_cache_loc = rt.locs[s:e]
        B = len(full)
        T = sum(ext)
        seq = torch.tensor(full, dtype=torch.int64, device=dev)
        ext_t = torch.tensor(ext, dtype=torch.int32, device=dev)
        start_loc = torch.cumsum(torch.tensor([0] + ext[:-1], device=dev), 0).to(torch.int32)
        rpi = torch.arange(B, dtype=torch.int64, device=dev)
        fb = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND, batch_size=B, seq_lens=seq, seq_lens_cpu=torch.tensor(full),
            extend_seq_lens=ext_t, extend_seq_lens_cpu=list(ext), extend_start_loc=start_loc,
            extend_prefix_lens=torch.tensor(prefix, dtype=torch.int32, device=dev),
            extend_prefix_lens_cpu=list(prefix),
            extend_num_tokens=T, req_pool_indices=rpi, out_cache_loc=out_cache_loc,
            positions=torch.cat([torch.arange(p, p + n, device=dev) for p, n in zip(prefix, ext)]),
            _original_forward_mode=None,
            tbo_parent_token_range=(chunk if (tbo and chunk is not None) else None),
            encoder_swa_compress_rows=None, input_ids=None, attn_cp_metadata=None,
        )
        # DeepseekV4AttnBackend._build_forward_metadata, prefill branch
        md = be.init_forward_metadata_prefill(
            max_seq_len=max(full), req_pool_indices=rpi, seq_lens=seq, seq_lens_cpu=list(full),
            out_cache_loc=out_cache_loc, num_tokens=T, extend_seq_lens=ext_t,
            extend_seq_lens_cpu=list(ext), extend_start_loc=start_loc, forward_batch=fb,
        )
        be.forward_metadata = md
        layer = SimpleNamespace(layer_id=0, tp_q_head_num=self.kernel_num_heads, v_head_dim=HEAD_DIM)
        positions = md.core_attn_metadata.positions
        assert torch.equal(positions[:T].long(), fb.positions.long()), "metadata positions != extend positions"
        return SimpleNamespace(pool=pool, be=be, fb=fb, md=md, layer=layer, T=T, seq_lens=list(full),
                               positions=positions)

    def _groups(self, seq_lens: List[int]) -> List[List[int]]:
        """Pack prompts into forwards of <= max_forward_tokens (SGLang chunked prefill granularity)."""
        groups, cur, n = [], [], 0
        for L in seq_lens:
            if cur and n + L > self.max_forward_tokens:
                groups.append(cur)
                cur, n = [], 0
            cur.append(L)
            n += L
        if cur:
            groups.append(cur)
        return groups

    # KV pool + backend + metadata shared by all instances with the same compress ratio, kernel heads and prompts
    # (layers run one after another, as in a model; one pool per layer would cost GBs per layer in the 61-layer harness)
    _SHARED_META: Dict[tuple, list] = {}

    def _metas(self, seq_lens: List[int], chunk: Optional[tuple] = None, tbo: bool = True):
        key = (self.ratio, self.kernel_num_heads, tuple(seq_lens),
               None if chunk is None else (tuple(chunk), bool(tbo)))
        if key not in V4Attention._SHARED_META:
            if chunk is None:
                V4Attention._SHARED_META[key] = [self._make_meta(g) for g in self._groups(list(seq_lens))]
            else:
                V4Attention._SHARED_META[key] = [self._make_meta(list(seq_lens), chunk=tuple(chunk), tbo=tbo)]
        return V4Attention._SHARED_META[key]

    # ---------------------------------------------------------------- forward
    @torch.inference_mode()
    def forward(self, x: torch.Tensor, seq_lens: List[int], idx_topk: Optional[torch.Tensor] = None,
                mark: Optional[Callable[[int], None]] = None, chunk: Optional[tuple] = None,
                tbo: bool = True) -> torch.Tensor:
        """x: the rows of this forward. chunk=None: all prompts from position 0 (T = sum(seq_lens)).
        chunk=(s, e), seq_lens=[L]: rows s..e-1 of the one prompt of length L, as an EXTEND with prefix s;
        chunks (0, s) .. (s', e) of the same layer must run in order (the prefix KV, compressed KV, indexer
        K and compressor state are read from the pool the earlier chunks wrote). tbo=True: metadata of a
        TBO child (paged indexer, as SGLang runs a two-chunk TBO split); tbo=False: a plain chunked-prefill
        forward (non-paged indexer when the chunk has >= 8192 rows). idx_topk: rows of this forward."""
        from sglang.kernels.ops.attention.dsv4 import fused_q_norm_rope, fused_rope_inplace
        from sglang.kernels.ops.quantization.fp8_group_major_quant_ue8m0 import (
            sglang_per_token_group_quant_fp8_dsv4_wo_a,
        )
        import deep_gemm

        mark = mark or (lambda k: None)
        metas = self._metas(seq_lens, chunk, tbo)
        T = x.shape[0]
        assert T == sum(m.T for m in metas) and x.dtype == torch.bfloat16
        H, G, KH = self.n_local_heads, self.n_local_groups, self.kernel_num_heads
        positions = torch.cat([m.positions for m in metas]) if len(metas) > 1 else metas[0].positions

        mark(0)
        # ---- stage 1: q / kv projections (MQALayer._forward_prepare, CUDA non-unified branch)
        qkv_a = _fp8_linear(x, self.wqkv_a)  # [T, 1536 + 512]
        q_lora = self.q_norm(qkv_a[:, :Q_LORA])  # BF16 normalized q_lora (also the indexer's input)
        q = _fp8_linear(q_lora, self.wq_b).view(T, H, HEAD_DIM)
        if KH != H:
            # Padded query heads (attention TP): SGLang V4 on CUDA uses new_empty (stale memory) here, V4.1 a
            # persistent zeroed buffer (_zero_padded_q). We keep one zeroed buffer per instance so the padded
            # heads hold zeros in every data mode (same kernel work, no stale data); sink 0, output dropped.
            if self._q_pad is None or self._q_pad.shape[0] < T:
                self._q_pad = x.new_zeros(T, KH, HEAD_DIM)
            q_padded = self._q_pad[:T]
            q_out = q_padded[:, :H, :]
        else:
            q_padded, q_out = None, torch.empty_like(q)
        fused_q_norm_rope(q, q_out, EPS, self.freqs_cis, positions)  # per-head RMS + RoPE (q_head_norm)
        attn_q = q_padded if q_padded is not None else q_out
        kv = qkv_a[:, Q_LORA:]
        off = 0
        for m in metas:
            sl = slice(off, off + m.T)
            off += m.T
            m.be.forward_metadata = m.md
            m.be.sparse_prefill_kv_buffer.forget_head()  # never reuse a previous forward's dequant
            # fused kv_norm + RoPE + FP8 quant + store into the paged SWA cache (584 B/token V4 layout)
            m.pool.set_swa_key_buffer_radix_fused_norm_rope(
                layer_id=0, swa_loc=m.be.get_swa_out_cache_loc(m.fb), kv=kv[sl], kv_weight=self.kv_norm_weight,
                eps=EPS, freqs_cis=self.freqs_cis, positions=m.positions,
            )
        mark(1)
        # ---- stage 2: indexer (C4 only) + compressor
        chosen = []
        off = 0
        for m in metas:
            sl = slice(off, off + m.T)
            off += m.T
            m.be.forward_metadata = m.md
            if self.indexer is not None:
                m.be.forward_c4_indexer(x=x[sl], q_lora=q_lora[sl], c4_indexer=self.indexer, forward_batch=m.fb)
                core = m.md.core_attn_metadata
                raw = core.c4_sparse_raw_indices[: m.T]
                if idx_topk is not None and self.keep_live_choice:
                    chosen.append(raw[:, :IDX_TOPK].clone())
                else:
                    chosen.append(raw[:, :IDX_TOPK])
                if idx_topk is not None:
                    # replay: the attention reads exactly the recorded positions in every data mode
                    raw[:, :IDX_TOPK].copy_(idx_topk[sl])
                    if raw.shape[1] > IDX_TOPK:
                        raw[:, IDX_TOPK:].fill_(-1)
            m.be.forward_core_compressor(x[sl], m.fb, 0, self.compressor)
        if chosen:
            self.last_idx_topk = torch.cat(chosen) if len(chosen) > 1 else chosen[0]
        mark(2)
        # ---- stage 3: sparse attention (FlashMLA sparse prefill over SWA window + compressed KV, attn_sink)
        outs = []
        off = 0
        for m in metas:
            sl = slice(off, off + m.T)
            off += m.T
            m.be.forward_metadata = m.md
            q_sl = attn_q[sl]
            o = m.be.forward(
                q=q_sl, k=q_sl, v=q_sl, layer=m.layer, forward_batch=m.fb,
                compress_ratio=self.ratio, attn_sink=self.attn_sink, save_kv_cache=False,
            )
            outs.append(o)
        o = torch.cat(outs) if len(outs) > 1 else outs[0]
        o = o[:, :H, :]
        mark(3)
        # ---- stage 4: inverse RoPE, grouped wo_a (FP8 einsum), wo_b
        fused_rope_inplace(o[..., -ROPE_DIM:], None, self.freqs_cis, positions=positions, inverse=True)
        o = o.view(T, G, -1)
        o_fp8, o_s = sglang_per_token_group_quant_fp8_dsv4_wo_a(o)
        y = torch.empty(T, G, O_LORA, device=o.device, dtype=torch.bfloat16)
        deep_gemm.fp8_einsum("bhr,hdr->bhd", (o_fp8, o_s), (self.wo_a_w.view(G, O_LORA, -1), self.wo_a_s), y,
                             recipe=(1, 1, 128))
        out = _fp8_linear(y.flatten(1), self.wo_b)
        mark(4)
        return out

    # ---------------------------------------------------------------- helpers for tests
    def record_indexer(self, x, seq_lens):
        """Run forward without replay and return the indexer's (T, 1024) choice."""
        self.forward(x, seq_lens)
        return self.last_idx_topk.clone()
