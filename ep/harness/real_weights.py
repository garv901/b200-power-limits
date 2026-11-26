"""Real DeepSeek-V4-Pro routed-expert weights from one checkpoint shard, in the ExpertBank layout.

Checkpoint format (model-000NN-of-00064.safetensors, read 2026-11-26):
  layers.L.ffn.experts.E.w1.weight  I8 [3072, 3584]   FP4 e2m1, 2 per byte (gate)
  layers.L.ffn.experts.E.w1.scale   F8_E8M0 [3072, 224]   one scale per 32 along K
  w3 = up (same shapes as w1), w2 = down: I8 [7168, 1536], F8_E8M0 [7168, 96]
This is DeepGEMM's FP4 B recipe (1, 32) with UE8M0 scales, so fp4 loads without requantising.
The nibble order inside a byte is assumed to be DeepGEMM's (low nibble = even element); a swap would only permute
pairs of weights, which does not change the bit statistics that set the power.
For wfmt fp8 the FP4 values are dequantised and cast to the FP8 128x128 recipe.
"""
import json, struct
import numpy as np
import torch

_E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])


class Shard:
    def __init__(self, path):
        self.f = open(path, 'rb')
        n = struct.unpack('<Q', self.f.read(8))[0]
        self.h = json.loads(self.f.read(n))
        self.base = 8 + n

    def get(self, name):
        m = self.h[name]
        a, b = m['data_offsets']
        self.f.seek(self.base + a)
        raw = np.frombuffer(self.f.read(b - a), dtype=np.uint8).copy()
        return torch.from_numpy(raw).view(*m['shape']) if m['dtype'] in ('I8', 'U8', 'F8_E8M0') else None, m['dtype']


def _e8m0_to_float(u8):
    return torch.pow(2.0, u8.float() - 127.0)


def _dequant_fp4(packed, sf):
    lo, hi = (packed & 0x0F).long(), (packed >> 4).long()
    vals = torch.stack([_E2M1.to(packed.device)[lo], _E2M1.to(packed.device)[hi]], dim=-1).view(packed.shape[0], -1)
    return (vals.view(vals.shape[0], -1, 32) * sf.unsqueeze(-1)).view(vals.shape[0], -1)


def loader(path, layer, shape, first_expert, n_local, wfmt):
    """Returns i -> ((w13_q, w13_sf), (w2_q, w2_sf)) for local expert i = global expert first_expert + i."""
    sh = Shard(path)
    from deep_gemm.utils import per_block_cast_to_fp8

    def one(i):
        e = first_expert + i
        t = {}
        for w in ('w1', 'w2', 'w3'):
            q, _ = sh.get(f'layers.{layer}.ffn.experts.{e}.{w}.weight')
            s, _ = sh.get(f'layers.{layer}.ffn.experts.{e}.{w}.scale')
            t[w] = (q.cuda().view(torch.int8), _e8m0_to_float(s.cuda()))
        w13 = (torch.cat([t['w1'][0], t['w3'][0]]), torch.cat([t['w1'][1], t['w3'][1]]))
        w2 = t['w2']
        if wfmt == 'fp4':
            assert w13[0].shape == (2 * shape.inter, shape.hidden // 2) and w2[0].shape == (shape.hidden, shape.inter // 2)
            return w13, w2
        a = _dequant_fp4(w13[0].view(torch.uint8), w13[1]).to(torch.bfloat16)
        b = _dequant_fp4(w2[0].view(torch.uint8), w2[1]).to(torch.bfloat16)
        return per_block_cast_to_fp8(a, use_ue8m0=True, gran_k=128), per_block_cast_to_fp8(b, use_ue8m0=True, gran_k=128)
    return one
