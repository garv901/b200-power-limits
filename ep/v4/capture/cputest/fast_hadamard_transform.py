"""CPU stand-in for fast_hadamard_transform.hadamard_transform (Sylvester Hadamard, last dim power of two)."""
import torch


def hadamard_transform(x, scale=1.0):
    n = x.size(-1)
    H = torch.ones(1, 1, dtype=torch.float32)
    while H.size(0) < n:
        H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    return (x.float() @ H.T * scale).to(x.dtype)
