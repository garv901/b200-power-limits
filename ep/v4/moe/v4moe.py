"""DeepSeek-V4-Pro MoE sub-block (router + routed experts + shared expert) with production kernels (SGLang 0.5.23 stack).

Paths (one call = one MoE layer for this rank's tokens; bf16 hidden in, bf16 out, activation quantisation included):
  EP (expert parallel, each rank its own tokens, data-parallel attention):
    G1  DeepEP ElasticBuffer dispatch (FP8, per-32 UE8M0) -> DeepGEMM m_grouped_fp8_fp4 L1 -> TileLang SwiGLU(+clamp,
        weight)->FP8 -> grouped L2 -> DeepEP combine; shared expert separately (DeepGEMM FP8 GEMMs). DeepSeek-style prefill.
    M   DeepGEMM Mega MoE (dispatch + L1 + SwiGLU + L2 + combine in one kernel) with the shared expert fused in, weights
        prepared as SGLang 0.5.23 build_mega_moe_experts_weights / build_mega_moe_shared_weights do.
    G2  vLLM / SGLang flashinfer default on SM100: FlashInfer trtllm-gen MXFP4 x MXFP8 fused routed MoE + NCCL all-gather
        (x, scales, top-k) / reduce-scatter; shared expert separately.
  TP (tensor parallel, every rank all tokens, 1/tp of every expert's intermediate columns):
    TPF FlashInfer trtllm-gen fused MoE with all 384 experts at I/tp + shared expert at I/tp; caller all-reduces the sum.

Routing: the router GEMM + sqrt-softplus + biased top-k (or the hash table on layers 0-2) runs on this mode's data every
call, then its choice is REPLACED by the replayed choice (`ids`, `w` from the trace), so zero data does the same work as
real data (PLAN.md zero-data rule). `last_live_ids` keeps what the router chose itself, for the zero-data demo.
"""
import json, os
import torch
import torch.distributed as dist
from safetensors import safe_open

H, I, E, K = 7168, 3072, 384, 6
ROUTE_SCALE, SWIGLU_LIMIT, N_HASH = 2.5, 10.0, 3


# ------------------------------------------------------------------------------------------------- checkpoint
class Ckpt:
    def __init__(self, d):
        self.dir = d
        self.map = json.load(open(os.path.join(d, 'model.safetensors.index.json')))['weight_map']
        self.h = {}

    def get(self, key, dev='cuda'):
        f = self.map[key]
        if f not in self.h:
            self.h[f] = safe_open(os.path.join(self.dir, f), framework='pt', device='cpu')
        return self.h[f].get_tensor(key).to(dev)

    def get_rows(self, key, r0, r1, dev='cuda'):
        """Rows r0..r1 of a tensor without reading the rest (safetensors slice on the first dim)."""
        f = self.map[key]
        if f not in self.h:
            self.h[f] = safe_open(os.path.join(self.dir, f), framework='pt', device='cpu')
        return self.h[f].get_slice(key)[r0:r1].to(dev)

    def has(self, key):
        return key in self.map


def load_routed(ck, L, e0, e1, i0=0, i1=I, dev='cuda'):
    """MXFP4 routed experts e0..e1-1, intermediate columns i0..i1 (TP slice).
    w13 int8 [n, 2*(i1-i0), H/2] = [gate rows | up rows], s13 uint8 e8m0 [n, 2*(i1-i0), H/32],
    w2 int8 [n, H, (i1-i0)/2], s2 uint8 [n, H, (i1-i0)/32]."""
    n, Ii = e1 - e0, i1 - i0
    p = f'layers.{L}.ffn.experts.'
    w13 = torch.empty(n, 2 * Ii, H // 2, dtype=torch.int8, device=dev)
    s13 = torch.empty(n, 2 * Ii, H // 32, dtype=torch.uint8, device=dev)
    w2 = torch.empty(n, H, Ii // 2, dtype=torch.int8, device=dev)
    s2 = torch.empty(n, H, Ii // 32, dtype=torch.uint8, device=dev)
    for j, e in enumerate(range(e0, e1)):
        w13[j, :Ii] = ck.get_rows(p + f'{e}.w1.weight', i0, i1, dev)
        w13[j, Ii:] = ck.get_rows(p + f'{e}.w3.weight', i0, i1, dev)
        s13[j, :Ii] = ck.get_rows(p + f'{e}.w1.scale', i0, i1, dev).view(torch.uint8)
        s13[j, Ii:] = ck.get_rows(p + f'{e}.w3.scale', i0, i1, dev).view(torch.uint8)
        w2[j] = ck.get(p + f'{e}.w2.weight', dev)[:, i0 // 2:i1 // 2]
        s2[j] = ck.get(p + f'{e}.w2.scale', dev).view(torch.uint8)[:, i0 // 32:i1 // 32]
    return dict(w13=w13, s13=s13, w2=w2, s2=s2)


def load_shared(ck, L, i0=0, i1=I, dev='cuda'):
    """FP8 shared expert, 128x128 block scales (e8m0). w13 [2*Ii, H] (gate | up), s13 [2*Ii/128, H/128] f32,
    w2 [H, Ii], s2 [H/128, Ii/128] f32. TP slice of the intermediate dim must be 128-aligned."""
    assert i0 % 128 == 0 and i1 % 128 == 0
    p = f'layers.{L}.ffn.shared_experts.'
    f = lambda n: torch.exp2(ck.get(p + n, dev).view(torch.uint8).float() - 127.0)
    w1, w3 = ck.get(p + 'w1.weight', dev)[i0:i1], ck.get(p + 'w3.weight', dev)[i0:i1]
    s1, s3 = f('w1.scale')[i0 // 128:i1 // 128], f('w3.scale')[i0 // 128:i1 // 128]
    w2, s2 = ck.get(p + 'w2.weight', dev)[:, i0:i1], f('w2.scale')[:, i0 // 128:i1 // 128]
    return dict(w13=torch.cat([w1, w3]).contiguous(), s13=torch.cat([s1, s3]).contiguous(),
                w2=w2.contiguous(), s2=s2.contiguous())


def load_gate(ck, L, dev='cuda'):
    g = {'w': ck.get(f'layers.{L}.ffn.gate.weight', dev).to(torch.bfloat16)}
    if L < N_HASH:
        g['tid2eid'] = ck.get(f'layers.{L}.ffn.gate.tid2eid', dev).long()
    else:
        g['bias'] = ck.get(f'layers.{L}.ffn.gate.bias', dev).float()
    return g


def synth_like(t, data, gen):
    """Same shape/dtype: 'zero' -> zeros; 'urand' -> uniform random bytes for packed FP4 / FP8 codes (every code equally
    likely), keeping the real scales (so the numbers have real magnitudes)."""
    if data == 'zero':
        return torch.zeros_like(t)
    if t.dtype in (torch.int8, torch.uint8):
        return torch.randint(-128, 128, t.shape, dtype=torch.int8, device=t.device, generator=gen).view(t.dtype)
    if t.dtype == torch.float8_e4m3fn:
        r = torch.randn(t.shape, device=t.device, generator=gen) * 0.5
        return r.to(torch.float8_e4m3fn)
    return t


def variant(bank, data, seed=0):
    """Weights of a data mode from the real bank: real -> itself; urand / zero -> same scales, synthetic codes."""
    if data == 'real':
        return bank
    g = torch.Generator(device='cuda'); g.manual_seed(1234 + seed)
    return {k: (synth_like(v, data, g) if k in ('w13', 'w2') else v) for k, v in bank.items()}


# ------------------------------------------------------------------------------------------------- router
class Router:
    def __init__(self, gate, L):
        self.g, self.L = gate, L
        self.last_live_ids = None

    def __call__(self, x, token_ids, ids_replay, w_replay):
        # SGLang MoEGate on CUDA: cuBLAS bf16 x bf16 -> fp32 router GEMM (linear_bf16_fp32)
        from sglang.kernels.ops.gemm.bf16_fp32 import linear_bf16_fp32
        sc = torch.nn.functional.softplus(linear_bf16_fp32(x, self.g['w'].to(torch.bfloat16))).sqrt()
        if 'tid2eid' in self.g:
            ids = self.g['tid2eid'][token_ids.long()]
        else:
            ids = (sc + self.g['bias']).topk(K, dim=-1).indices
        w = sc.gather(1, ids)
        w = w / w.sum(-1, keepdim=True).clamp(min=1e-20) * ROUTE_SCALE
        self.last_live_ids = ids
        if ids_replay is None:        # live routing (only for the zero-data demo)
            return ids, w.float()
        return ids_replay, w_replay   # the replayed choice (identical in every data mode)


# ------------------------------------------------------------------------------------------------- shared expert (separate)
def _tl_ops():
    import importlib.util, sys
    if 'tilelang_ops' in sys.modules:
        return sys.modules['tilelang_ops']
    p = os.environ.get('TILELANG_OPS', '/scratch/garv901/megamoe/src/DeepGEMM/third-party/tilelang_ops/__init__.py')
    spec = importlib.util.spec_from_file_location('tilelang_ops', p)
    m = importlib.util.module_from_spec(spec); sys.modules['tilelang_ops'] = m; spec.loader.exec_module(m)
    return m


class Shared:
    """FP8 shared expert: DeepGEMM fp8_gemm_nt (1x128 activations, 128x128 weights), Triton cast / SwiGLU+clamp (act.py)."""

    def __init__(self, sw):
        self.s = sw
        self.Ii = sw['w2'].shape[1]

    def __call__(self, x):
        import deep_gemm
        from act import cast_fp8, swiglu_clamp_fp8
        T = x.shape[0]
        h = torch.empty(T, 2 * self.Ii, dtype=torch.bfloat16, device='cuda')
        deep_gemm.fp8_gemm_nt(cast_fp8(x), (self.s['w13'], self.s['s13']), h)
        y = torch.empty(T, H, dtype=torch.bfloat16, device='cuda')
        deep_gemm.fp8_gemm_nt(swiglu_clamp_fp8(h, SWIGLU_LIMIT), (self.s['w2'], self.s['s2']), y)
        return y


# ------------------------------------------------------------------------------------------------- weight formats
def dg_sf(s, n, k, groups):
    import deep_gemm
    return deep_gemm.transform_sf_into_required_layout(torch.exp2(s.float() - 127.0).contiguous(), n, k, (1, 32), groups)


def mega_weights(rb, sw):
    """SGLang 0.5.23 build_mega_moe_experts_weights + build_mega_moe_shared_weights (fp8xfp4)."""
    import deep_gemm
    from sglang.srt.layers.moe.mega_moe import (_interleave_mega_moe_l1_weights, _transpose_mega_moe_sf_for_utccp)
    n_g = rb['w13'].shape[0]
    w13_sf = dg_sf(rb['s13'], 2 * I, H, n_g)
    w2_sf = dg_sf(rb['s2'], H, I, n_g)
    w13i, w13_sfi = _interleave_mega_moe_l1_weights((rb['w13'], w13_sf), 'fp8xfp4')
    l1 = (w13i, _transpose_mega_moe_sf_for_utccp(w13_sfi))
    l2 = (rb['w2'], _transpose_mega_moe_sf_for_utccp(w2_sf))
    # shared expert: 128x128 block scales -> per-32 along k, recipe (128, 32)
    def ssf(w, s):
        n, k = w.shape
        return deep_gemm.transform_sf_into_required_layout(s.repeat_interleave(4, dim=-1).contiguous(), mn=n, k=k,
                                                           recipe=(128, 32), disable_ue8m0_cast=False)
    sh = deep_gemm.transform_weights_for_mega_moe((sw['w13'], ssf(sw['w13'], sw['s13'])), (sw['w2'], ssf(sw['w2'], sw['s2'])))
    return l1, l2, sh


def fi_weights(rb, Ii):
    """vLLM 0.33 convert_weight_to_mxfp4_moe_kernel_format, TRTLLM branch (megamoe/bench.py)."""
    from flashinfer.fp4_quantization import nvfp4_block_scale_interleave
    from flashinfer.fused_moe.core import get_w2_permute_indices_with_cache
    cache = {}
    w13, s13, w2, s2 = rb['w13'], rb['s13'], rb['w2'], rb['s2']
    El, N2, _ = w13.shape
    w13 = torch.stack([w13[:, Ii:], w13[:, :Ii]], dim=2).reshape(w13.shape)
    s13 = torch.stack([s13[:, Ii:], s13[:, :Ii]], dim=2).reshape(s13.shape)
    out = []
    for w, s, (n, k) in ((w13, s13, (N2, H)), (w2, s2, (H, Ii))):
        p = get_w2_permute_indices_with_cache(cache, w[0].view(torch.uint8), 128).to(w.device)
        wq = w.view(torch.uint8)[:, p].contiguous()
        ps = get_w2_permute_indices_with_cache(cache, s[0].view(torch.uint8), 128, num_elts_per_sf=16).to(w.device)
        ss = s.view(torch.uint8)[:, ps].contiguous()
        ss = nvfp4_block_scale_interleave(ss.reshape(El * n, k // 32)).reshape(El, n, k // 32).view(torch.float8_e4m3fn)
        out += [wq, ss]
    return out


# ------------------------------------------------------------------------------------------------- paths
class MoE:
    """One MoE layer object holding the weights of one data mode, for one path.
    forward(x, token_ids, ids, w, mark) -> (T, H) bf16 output (EP: combined for this rank's tokens; TP: this rank's
    partial sum, caller all-reduces). mark(k): 0 start, 1 after router, 2 after routed+shared experts."""

    def __init__(self, path, L, rb, sw, gate, group, ep_rank, n_ranks, T_max, tp=1):
        self.path, self.L, self.group, self.rank, self.N, self.T_max, self.tp = path, L, group, ep_rank, n_ranks, T_max, tp
        self.router = Router(gate, L)
        self.El = rb['w13'].shape[0]
        self.e0 = ep_rank * self.El if path != 'TPF' else 0
        self.Ii = rb['w2'].shape[2] * 2
        import deep_gemm
        if path in ('G1', 'G1tbo'):
            self.l1 = (rb['w13'], dg_sf(rb['s13'], 2 * I, H, self.El))
            self.l2 = (rb['w2'], dg_sf(rb['s2'], H, I, self.El))
            self.shared = Shared(sw)
        elif path == 'M':
            self.l1, self.l2, self.sh = mega_weights(rb, sw)
        elif path in ('G2', 'G2tbo', 'TPF'):
            self.fi = fi_weights(rb, self.Ii)
            self.alpha = torch.ones(self.El, device='cuda')
            self.beta = torch.zeros(self.El, device='cuda')
            self.clamp = torch.full((self.El,), SWIGLU_LIMIT, device='cuda')
            self.shared = Shared(sw)
        else:
            raise ValueError(path)

    # -- shared resources (buffers) are per path and per process, built once
    _ep = None
    _mega = None

    @classmethod
    def ep_buffer(cls, group, T):
        import deep_ep
        if cls._ep is None:
            cls._ep = deep_ep.ElasticBuffer(group, num_max_tokens_per_rank=T, hidden=H, num_topk=K, use_fp8_dispatch=True,
                                            explicitly_destroy=True, allow_multiple_reduction=False,
                                            num_gpu_timeout_secs=60, num_cpu_timeout_secs=120)
        return cls._ep

    @classmethod
    def mega_buffer(cls, group, T):
        import deep_gemm
        if cls._mega is None:
            cls._mega = deep_gemm.get_symm_buffer_for_mega_moe(group, E, T, K, H, I, num_shared_experts=1, mma_type='fp8xfp4')
        return cls._mega

    @classmethod
    def destroy_buffers(cls):
        if cls._ep is not None:
            cls._ep.destroy(); cls._ep = None
        if cls._mega is not None:
            cls._mega.destroy(); cls._mega = None

    def forward(self, x, token_ids, ids, w, mark=None, router_x=None, router=None):
        """router_x: input for the router only (the zero-data runs pass the real activations here: the router's top-k
        is a radix select whose run time depends on the values, 3.5-4x faster on all-equal zero scores, and its output is
        replaced by the replay anyway)."""
        mark = mark or (lambda k: None)
        mark(0)
        ids, w = (router or self.router)(x if router_x is None else router_x, token_ids, ids, w)
        mark(1)
        y = getattr(self, '_' + self.path)(x, ids, w)
        mark(2)
        return y

    def _g1_quant(self, x, ids, w):
        import deep_gemm
        T = x.shape[0]
        self.align = deep_gemm.get_theoretical_mk_alignment_for_contiguous_layout()
        deep_gemm.set_mk_alignment_for_contiguous_layout(self.align)
        xq = torch.empty(T, H, dtype=torch.float8_e4m3fn, device='cuda')
        xs = torch.empty(T, H // 128, dtype=torch.int32, device='cuda')
        di = torch.empty(T, K, dtype=torch.int64, device='cuda'); dw = torch.empty(T, K, dtype=torch.float32, device='cuda')
        deep_gemm.mega_moe_pre_dispatch(x, ids.to(torch.int32), w.float(), xq, xs, di, dw, num_tokens=T, group_size=32,
                                        mma_type='fp8xfp4')
        return xq, xs, ids.to(torch.int64), w.float()

    def _g1_dispatch(self, xq, xs, ids, w, **kw):
        ep = MoE.ep_buffer(self.group, self.T_max)
        # do_cpu_sync=True is DeepEP's default (exact receive counts from the host, exactly sized expert buffers).
        # With False, every dispatch sizes its buffers for the worst case (8 ranks x 16384 x 6 rows, 11.4 GB for the L2
        # output), and the two in-flight micro-batches of G1tbo / G1L ran out of memory and thrashed the allocator
        # (G1tbo pass 8 s instead of ~1.3 s, run dbo1, 2026-11-27).
        return ep.dispatch((xq, xs), topk_idx=ids, topk_weights=w, num_experts=E, expert_alignment=self.align,
                           do_cpu_sync=True, do_handle_copy=False, do_expand=True, use_tma_aligned_col_major_sf=True, **kw)

    def _G1tbo(self, x, ids, w):
        """SGLang-style two-batch overlap inside the MoE (megamoe/bench.py PathG1tbo + shared expert): the tokens are split
        in two halves; dispatch / combine of one half run async on DeepEP's comm stream while the other half's expert GEMMs
        (on 148 - comm SMs) and the shared expert run on the compute stream."""
        import deep_gemm
        T = x.shape[0]; h = T // 2
        ep = MoE.ep_buffer(self.group, self.T_max)
        if not hasattr(self, 'comm_sms'):
            try:
                self.comm_sms = int(ep.get_theoretical_num_sms(E, K))
            except Exception:
                self.comm_sms = 24
        xq, xs, ids, w = self._g1_quant(x, ids, w)
        A, B = slice(0, h), slice(h, T)
        ra, _, wa, ha, _ = self._g1_dispatch(xq[A], xs[A], ids[A], w[A])
        rb, _, wb, hb, evb = self._g1_dispatch(xq[B], xs[B], ids[B], w[B], async_with_compute_stream=True,
                                               allocate_on_comm_stream=True)
        old = deep_gemm.get_num_sms(); g = old - self.comm_sms; deep_gemm.set_num_sms(g - g % 2)
        try:
            ya = self._g1_expert(ra, wa, ha)
            sh = self.shared(x)
            evb.current_stream_wait()
            oa, _, eva = ep.combine(ya, handle=ha, async_with_compute_stream=True, allocate_on_comm_stream=True)
            yb = self._g1_expert(rb, wb, hb)
        finally:
            deep_gemm.set_num_sms(old)
        eva.current_stream_wait()
        ob = ep.combine(yb, handle=hb)[0]
        return torch.cat([oa, ob]) + sh

    def _g1_expert(self, recv_x, recv_w, handle):
        import deep_gemm
        n = recv_x[0].size(0)
        l1_y = torch.empty(n, 2 * I, dtype=torch.bfloat16, device='cuda')
        deep_gemm.m_grouped_fp8_fp4_gemm_nt_contiguous(recv_x, self.l1, l1_y, handle.psum_num_recv_tokens_per_expert,
                                                       use_psum_layout=True, recipe=(1, 1, 32))
        a = _tl_ops().swiglu_apply_weight_to_fp8(x=l1_y, topk_weights=recv_w, avail_tokens=handle.psum_num_recv_tokens_per_expert[-1],
                                                 num_per_channels=32, use_col_major_scales=True, clamp_value=SWIGLU_LIMIT,
                                                 fast_math=True, round_scale=True, ue8m0_scale=True, output_bf16=False)
        l2_y = torch.empty(n, H, dtype=torch.bfloat16, device='cuda')
        deep_gemm.m_grouped_fp8_fp4_gemm_nt_contiguous(a, self.l2, l2_y, handle.psum_num_recv_tokens_per_expert,
                                                       use_psum_layout=True, recipe=(1, 1, 32))
        return l2_y

    def _G1(self, x, ids, w):
        xq, xs, ids, w = self._g1_quant(x, ids, w)
        recv_x, _, recv_w, handle, _ = self._g1_dispatch(xq, xs, ids, w)
        y = MoE.ep_buffer(self.group, self.T_max).combine(self._g1_expert(recv_x, recv_w, handle), handle=handle)[0]
        return y + self.shared(x)

    def _M(self, x, ids, w):
        import deep_gemm
        from sglang.kernels.ops.moe.dsv4 import mega_moe_pre_dispatch
        T = x.shape[0]
        buf = MoE.mega_buffer(self.group, self.T_max)
        bm = deep_gemm.get_block_m_for_mega_moe(num_ranks=buf.group.size(), num_experts=buf.num_experts,
                                                num_max_tokens_per_rank=buf.num_max_tokens_per_rank, num_tokens=max(T, 1),
                                                num_topk=buf.num_topk, mma_type=buf.mma_type)
        mega_moe_pre_dispatch(x, ids.to(torch.int32), w.float(), buf.x, buf.x_sf, buf.topk_idx, buf.topk_weights,
                              quant_group_size=32, shared_x_sf=buf.shared_l1_acts_sf, shared_block_m=bm, copy_topk=True)
        y = torch.empty(T, H, dtype=torch.bfloat16, device='cuda')
        old = deep_gemm.get_num_sms()
        deep_gemm.set_num_sms(old - 2 - (old - 2) % 2)        # SGLang reserves 2 SMs (SGLANG_OPT_DEEPGEMM_MEGA_MOE_RESERVED_SMS)
        try:
            deep_gemm.fp8_fp4_mega_moe(y, self.l1, self.l2, buf, shared_l1_weights=self.sh[0], shared_l2_weights=self.sh[1],
                                       activation='swiglu', activation_clamp=SWIGLU_LIMIT, fast_math=True, recipe=(1, 1, 32))
        finally:
            deep_gemm.set_num_sms(old)
        return y

    def _fi(self, xq, xs, ids, w, out, num_tokens):
        from flashinfer.fused_moe import trtllm_fp4_block_scale_routed_moe
        w13, s13, w2, s2 = self.fi
        trtllm_fp4_block_scale_routed_moe(
            topk_ids=(ids, w), routing_bias=None, hidden_states=xq, hidden_states_scale=xs,
            gemm1_weights=w13, gemm1_weights_scale=s13, gemm1_bias=None, gemm1_alpha=self.alpha, gemm1_beta=self.beta,
            gemm1_clamp_limit=self.clamp, gemm2_weights=w2, gemm2_weights_scale=s2, gemm2_bias=None,
            output1_scale_scalar=None, output1_scale_gate_scalar=None, output2_scale_scalar=None,
            num_experts=E, top_k=K, n_group=None, topk_group=None, intermediate_size=self.Ii,
            local_expert_offset=self.e0, local_num_experts=self.El, routed_scaling_factor=None,
            routing_method_type=1, do_finalize=True, enable_pdl=True, output=out, tune_max_num_tokens=max(8, num_tokens))
        return out

    def _quant_fi(self, x, ids, w):
        from flashinfer import mxfp8_quantize
        T = x.shape[0]
        xq, xs = mxfp8_quantize(x, is_sf_swizzled_layout=False)
        return xq.view(torch.uint8), xs.view(T, H // 32), torch.cat([ids.to(torch.int32), w.float().view(torch.int32)], 1)

    def _g2_ag(self, parts):
        N, g = self.N, self.group
        outs = [torch.empty((N * p.shape[0],) + tuple(p.shape[1:]), dtype=p.dtype, device='cuda') for p in parts]
        with dist._coalescing_manager(group=g, device=torch.device('cuda')):
            for o, p in zip(outs, parts):
                dist.all_gather_into_tensor(o, p, group=g)
        return outs

    def _g2_moe(self, xq, xs, rt):
        n = xq.shape[0]
        full = torch.empty(n, H, dtype=torch.bfloat16, device='cuda')
        self._fi(xq.view(torch.float8_e4m3fn), xs.reshape(-1).view(torch.float8_e4m3fn).reshape(n, -1),
                 rt[:, :K].contiguous(), rt[:, K:].contiguous().view(torch.float32), full, n)
        return full

    def _g2_rs(self, full, Tl):
        y = torch.empty(Tl, H, dtype=torch.bfloat16, device='cuda')
        dist.reduce_scatter_tensor(y, full, group=self.group)
        return y

    def _G2(self, x, ids, w):
        T = x.shape[0]
        full = self._g2_moe(*self._g2_ag(list(self._quant_fi(x, ids, w))))
        return self._g2_rs(full, T) + self.shared(x)

    def _G2tbo(self, x, ids, w):
        """vLLM DBO style (megamoe/bench.py PathG2tbo + shared expert): two micro-batches; the all-gather of b and the
        reduce-scatter of a run on a side stream while the other half's fused MoE runs."""
        T = x.shape[0]; h = T // 2
        if not hasattr(self, 'side'):
            self.side = torch.cuda.Stream()
        comm, main = self.side, torch.cuda.current_stream()
        xq, xs, rt = self._quant_fi(x, ids, w)
        pa = [t[:h].contiguous() for t in (xq, xs, rt)]
        pb = [t[h:].contiguous() for t in (xq, xs, rt)]
        ga = self._g2_ag(pa)
        comm.wait_stream(main)
        with torch.cuda.stream(comm):
            gb = self._g2_ag(pb)
        sh = self.shared(x)
        fa = self._g2_moe(*ga)
        comm.wait_stream(main)
        with torch.cuda.stream(comm):
            ya = self._g2_rs(fa, h)
        main.wait_stream(comm)
        fb = self._g2_moe(*gb)
        yb = self._g2_rs(fb, T - h)
        main.wait_stream(comm)
        for t in ga + gb + [fa, ya] + pb:
            t.record_stream(comm)
        return torch.cat([ya, yb]) + sh

    def _TPF(self, x, ids, w):
        T = x.shape[0]
        xq, xs, _ = self._quant_fi(x, ids, w)
        out = torch.empty(T, H, dtype=torch.bfloat16, device='cuda')
        self._fi(xq.view(torch.float8_e4m3fn), xs.reshape(-1).view(torch.float8_e4m3fn).reshape(T, -1),
                 ids.to(torch.int32).contiguous(), w.float().contiguous(), out, T)
        return out + self.shared(x)     # partial sum over this rank's columns; the caller all-reduces


# ------------------------------------------------------------------------------------------------- reference
E2M1 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], dtype=torch.float32)


def dequant_mxfp4(wq, s):
    lut = E2M1.to(wq.device)
    u = wq.view(torch.uint8)
    x = torch.stack([lut[(u & 0xF).long()], lut[(u >> 4).long()]], -1).flatten(-2)
    return x * torch.exp2(s.float() - 127.0).repeat_interleave(32, -1)


def reference(x, ids, w, rb, sw, e0, El):
    """fp32: routed experts of this rank's slice (rows routed to e0..e0+El-1) + shared expert."""
    Ii = rb['w2'].shape[2] * 2
    X = x.float(); Y = torch.zeros_like(X)
    for e in torch.unique(ids).tolist():
        if not (e0 <= e < e0 + El):
            continue
        j = e - e0
        tok, kk = torch.where(ids == e)
        gu = X[tok] @ dequant_mxfp4(rb['w13'][j], rb['s13'][j]).T
        g, u = gu[:, :Ii].clamp(max=SWIGLU_LIMIT), gu[:, Ii:].clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT)
        Y.index_add_(0, tok, (torch.nn.functional.silu(g) * u * w[tok, kk, None].float()) @ dequant_mxfp4(rb['w2'][j], rb['s2'][j]).T)
    if sw is not None:
        d = lambda wt, s: wt.float() * s.repeat_interleave(128, 0).repeat_interleave(128, 1)[:wt.shape[0], :wt.shape[1]]
        gu = X @ d(sw['w13'], sw['s13']).T
        Is = sw['w2'].shape[1]
        g, u = gu[:, :Is].clamp(max=SWIGLU_LIMIT), gu[:, Is:].clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT)
        Y += (torch.nn.functional.silu(g) * u) @ d(sw['w2'], sw['s2']).T
    return Y
