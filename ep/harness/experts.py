"""Routed-expert compute with DeepGEMM: FP8 m-grouped GEMM in the contiguous layout (prefill path).

One expert layer = gate_up GEMM (N = 2*inter, K = hidden) -> SiLU*up -> FP8 cast -> down GEMM (N = hidden, K = inter).
Quantization follows DeepGEMM's SM100 recipe: 1x128 per-token scales for activations, 128x128 block
scales for weights, UE8M0 scale format (kernel 1D1D).
"""
import torch
import deep_gemm
from deep_gemm.utils import align, per_token_cast_to_fp8, per_block_cast_to_fp8


def mk_alignment():
    a = deep_gemm.get_theoretical_mk_alignment_for_contiguous_layout()
    deep_gemm.set_mk_alignment_for_contiguous_layout(a)
    return a


def make_tensor(shape, data, device='cuda', gen=None):
    if data == 'zero':
        return torch.zeros(shape, dtype=torch.bfloat16, device=device)
    return torch.randn(shape, dtype=torch.bfloat16, device=device, generator=gen)


def cast_act(x):
    return per_token_cast_to_fp8(x, use_ue8m0=True, gran_k=128)


def cast_weights(w):
    """w: (E, N, K) bf16 -> (fp8 (E, N, K), sf (E, N/128, K/128))."""
    e, n, k = w.shape
    q = torch.empty_like(w, dtype=torch.float8_e4m3fn)
    sf = torch.empty((e, (n + 127) // 128, (k + 127) // 128), device=w.device, dtype=torch.float)
    for i in range(e):
        q[i], sf[i] = per_block_cast_to_fp8(w[i], use_ue8m0=True, gran_k=128)
    return q, sf


class ExpertBank:
    """The local experts of one rank, with random or zero weights."""

    def __init__(self, shape, n_local, data='urand', seed=0, keep_bf16_expert0=False):
        g = torch.Generator(device='cuda').manual_seed(seed)
        self.shape, self.n_local, self.data = shape, n_local, data
        n1, k1 = shape.gate_up_nk()
        n2, k2 = shape.down_nk()
        # Build and cast one expert at a time so the bf16 copy never holds all experts.
        self.w13 = (torch.empty((n_local, n1, k1), dtype=torch.float8_e4m3fn, device='cuda'),
                    torch.empty((n_local, n1 // 128, k1 // 128), dtype=torch.float, device='cuda'))
        self.w2 = (torch.empty((n_local, n2, k2), dtype=torch.float8_e4m3fn, device='cuda'),
                   torch.empty((n_local, n2 // 128, k2 // 128), dtype=torch.float, device='cuda'))
        self.ref = None
        for i in range(n_local):
            a = make_tensor((n1, k1), data, gen=g) / k1 ** 0.5
            b = make_tensor((n2, k2), data, gen=g) / k2 ** 0.5
            self.w13[0][i], self.w13[1][i] = per_block_cast_to_fp8(a, use_ue8m0=True, gran_k=128)
            self.w2[0][i], self.w2[1][i] = per_block_cast_to_fp8(b, use_ue8m0=True, gran_k=128)
            if i == 0 and keep_bf16_expert0:
                self.ref = (a, b)


def contiguous_layout(tokens_per_expert, alignment, device='cuda'):
    """Row -> expert index (-1 for padding rows), and the padded row count."""
    rows = [align(int(t), alignment) for t in tokens_per_expert]
    m = sum(rows)
    layout = torch.full((m,), -1, dtype=torch.int32, device=device)
    start = 0
    for e, (t, r) in enumerate(zip(tokens_per_expert, rows)):
        layout[start:start + int(t)] = e
        start += r
    return layout, m


def gate_up(x_fp8, bank, layout, out=None, use_psum_layout=False):
    m = x_fp8[0].shape[0]
    out = out if out is not None else torch.empty((m, bank.w13[0].shape[1]), dtype=torch.bfloat16, device='cuda')
    deep_gemm.m_grouped_fp8_fp4_gemm_nt_contiguous(x_fp8, bank.w13, out, layout, use_psum_layout=use_psum_layout)
    return out


def down(h_fp8, bank, layout, out=None, use_psum_layout=False):
    m = h_fp8[0].shape[0]
    out = out if out is not None else torch.empty((m, bank.w2[0].shape[1]), dtype=torch.bfloat16, device='cuda')
    deep_gemm.m_grouped_fp8_fp4_gemm_nt_contiguous(h_fp8, bank.w2, out, layout, use_psum_layout=use_psum_layout)
    return out


def swiglu(h):
    g, u = h.chunk(2, dim=-1)
    return torch.nn.functional.silu(g) * u


def expert_layer(x_fp8, bank, layout, use_psum_layout=False):
    from act_quant import swiglu_quant
    h = gate_up(x_fp8, bank, layout, use_psum_layout=use_psum_layout)
    return down(swiglu_quant(h), bank, layout, use_psum_layout=use_psum_layout)


def calc_diff(x, y):
    x, y = x.double(), y.double()
    return (1 - 2 * (x * y).sum() / (x * x + y * y).sum()).item()


def psum_to_row_layout(psum, m, alignment):
    """DeepEP expanded-layout prefix sums -> DeepGEMM per-row layout (expert index, -1 on padding rows).
    psum[i] = aligned start of expert i + its real token count; expert i+1 starts at align(psum[i])."""
    ends = psum.long()
    starts = torch.zeros_like(ends)
    starts[1:] = (ends[:-1] + alignment - 1) // alignment * alignment
    rows = torch.arange(m, device=psum.device)
    e = torch.searchsorted(starts, rows, right=True) - 1
    return torch.where(rows < ends[e], e, -1).int()
