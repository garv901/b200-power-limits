"""Routing generator: top-k expert choices with a set imbalance between EP ranks.

The imbalance is the routed load of the straggler rank divided by the mean load of a rank.
Inside a rank, the experts get the same share (no hot expert), so a straggler has more tokens on
each of its experts.

skew kinds:
  none        all ranks have the same expected load (imbalance must be 1.0)
  persistent  rank 0 is the straggler in every layer and every pass
  rotating    the straggler rank is (layer + pass) % ep, so each rank is the straggler in 1/ep of the layers

Each rank makes the choices of its own tokens with a seed from (seed, pass, layer, rank), so the
tables are the same for the urand and zero runs and for a rerun.
"""
import torch


def straggler_of(kind, layer, pass_idx, ep):
    if kind == 'none':
        return None
    if kind == 'persistent':
        return 0
    if kind == 'rotating':
        return (layer + pass_idx) % ep
    raise ValueError(kind)


def rank_shares(ep, imbalance, straggler):
    """Expected share of the routed load on each rank."""
    if straggler is None:
        assert abs(imbalance - 1.0) < 1e-9, 'skew none needs imbalance 1.0'
        return [1.0 / ep] * ep
    assert 1.0 <= imbalance < ep
    hot = imbalance / ep
    cold = (1.0 - hot) / (ep - 1)
    return [hot if r == straggler else cold for r in range(ep)]


def topk_idx(tokens, experts, topk, ep, shares, seed, device='cuda'):
    """(tokens, topk) int64 expert ids, distinct in each row, rank r chosen with probability shares[r]."""
    local = experts // ep
    w = torch.tensor([shares[e // local] / local for e in range(experts)], dtype=torch.float, device=device)
    g = torch.Generator(device=device).manual_seed(seed)
    return torch.multinomial(w.expand(tokens, experts), topk, replacement=False, generator=g)


def layer_seed(seed, pass_idx, layer, rank):
    return ((seed * 1_000_003 + pass_idx) * 1_009 + layer) * 131 + rank


def make_tables(shape, tokens, ep, rank, kind, imbalance, layers, passes, seed=0, device='cuda'):
    """tables[p][l] = (tokens, topk) expert ids of this rank's tokens, for `passes` distinct passes."""
    out = []
    for p in range(passes):
        row = []
        for l in range(layers):
            s = rank_shares(ep, imbalance, straggler_of(kind, l, p, ep))
            row.append(topk_idx(tokens, shape.experts, shape.topk, ep, s, layer_seed(seed, p, l, rank), device))
        out.append(row)
    return out


def rank_loads(idx_all_ranks, experts, ep):
    """Routed (token, expert) pairs on each rank, from the tables of all ranks (for checks)."""
    local = experts // ep
    loads = torch.zeros(ep, dtype=torch.long)
    for idx in idx_all_ranks:
        loads += torch.bincount((idx.flatten() // local).cpu(), minlength=ep)
    return loads
