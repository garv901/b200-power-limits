"""Smoke test: build V4Attention for one layer and run a forward. Usage: python smoke.py LAYER T [tp_size]"""
import sys
import time

import torch

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from v4attn import V4Attention, load_attn_weights  # noqa: E402

layer = int(sys.argv[1]) if len(sys.argv) > 1 else 10
T = int(sys.argv[2]) if len(sys.argv) > 2 else 4096
tp = int(sys.argv[3]) if len(sys.argv) > 3 else 1
t0 = time.time()
W = load_attn_weights(None, layer)
print("loaded", len(W), "tensors in", round(time.time() - t0, 1), "s", flush=True)
att = V4Attention(layer, W, tp_rank=0, tp_size=tp)
torch.manual_seed(0)
x = (torch.randn(T, 7168, device="cuda") * 1.0).to(torch.bfloat16)
out = att.forward(x, [T])
torch.cuda.synchronize()
print("out", out.shape, out.dtype, "rms", out.float().pow(2).mean().sqrt().item(), "nan", out.isnan().any().item())
if att.last_idx_topk is not None:
    print("idx", att.last_idx_topk.shape, att.last_idx_topk[T - 1, :8].tolist(), att.last_idx_topk[5, :4].tolist())
out2 = att.forward(x, [T], idx_topk=att.last_idx_topk.clone() if att.last_idx_topk is not None else None)
torch.cuda.synchronize()
print("replay same-choice max diff", (out2.float() - out.float()).abs().max().item())
