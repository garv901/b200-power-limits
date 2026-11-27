"""Smoke test of the reference inference kernels (tilelang 0.1.8 JIT + fast_hadamard_transform) on one GPU."""
import os, sys, torch
sys.path.insert(0, '/work/ref/inference')
import kernel as K
torch.manual_seed(0); d = 'cuda'
x = torch.randn(256, 7168, device=d, dtype=torch.bfloat16)
w = torch.randn(1024, 7168, device=d, dtype=torch.bfloat16)
xq, xs = K.act_quant(x, 128, 'ue8m0', torch.float8_e8m0fnu)
wq, ws = K.act_quant(w, 128, 'ue8m0', torch.float8_e8m0fnu)   # per-row 128 blocks
wsb = ws.view(8, 128, 56).float().amax(1).to(torch.float8_e8m0fnu)  # crude block scale just for compile; recompute w
wq = (w.float().view(8, 128, 56, 128) / wsb.float()[:, None, :, None]).clamp(-448, 448).to(torch.float8_e4m3fn).view(1024, 7168)
torch.set_default_dtype(torch.bfloat16)
y = K.fp8_gemm(xq, xs, wq, wsb, torch.float8_e8m0fnu)
ref = x.float() @ w.float().T
print('fp8_gemm rel err', ((y.float() - ref).norm() / ref.norm()).item())
w4, s4 = K.fp4_act_quant(w, 32)
y4 = K.fp4_gemm(xq, xs, w4, s4, torch.float8_e8m0fnu)
print('fp4_gemm rel err', ((y4.float() - ref).norm() / ref.norm()).item())
q = torch.randn(1, 512, 16, 512, device=d, dtype=torch.bfloat16); kv = torch.randn(1, 600, 512, device=d, dtype=torch.bfloat16)
idx = torch.randint(0, 600, (1, 512, 256), device=d, dtype=torch.int32); sink = torch.zeros(16, device=d, dtype=torch.float32)
o = K.sparse_attn(q, kv, sink, idx, 512 ** -0.5)
g = kv[0][idx[0].long()].float(); sc = torch.einsum('shd,skd->shk', q[0].float(), g) * 512 ** -0.5
p = torch.cat([sc, sink[None, :, None].expand(512, 16, 1)], -1).softmax(-1)[..., :-1]
oref = torch.einsum('shk,skd->shd', p, g)
print('sparse_attn rel err', ((o[0].float() - oref).norm() / oref.norm()).item())
mixes = torch.randn(1, 64, 24, device=d, dtype=torch.float32); pre, post, comb = K.hc_split_sinkhorn(mixes, torch.ones(3, device=d, dtype=torch.float32), torch.zeros(24, device=d, dtype=torch.float32))
print('sinkhorn comb row/col sums', comb.sum(-1).mean().item(), comb.sum(-2).mean().item())
from fast_hadamard_transform import hadamard_transform
h = hadamard_transform(torch.randn(4, 128, device=d, dtype=torch.bfloat16), scale=128 ** -0.5)
print('hadamard ok', h.shape, torch.cuda.get_device_name())
