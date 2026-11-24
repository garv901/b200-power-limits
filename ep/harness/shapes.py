"""MoE shapes of the models in the study (routed experts only), from each model's config.json.

Only the shapes go into the harness: the weights are random (or zero), the routing is ours.
Sources (read 2026-11-24):
  DeepSeek-V4-Pro    https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/main/config.json
  DeepSeek-V4-Flash  https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/config.json
  Qwen3-Coder-Next   https://huggingface.co/Qwen/Qwen3-Coder-Next (model card)
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class MoEShape:
    name: str
    hidden: int          # model hidden size (K of gate/up, N of down)
    inter: int           # routed-expert intermediate size
    experts: int         # routed experts
    topk: int            # routed experts per token
    layers: int          # MoE layers (all layers are MoE in the harness)

    def gate_up_nk(self):
        return 2 * self.inter, self.hidden   # fused gate+up: N = 2*inter, K = hidden

    def down_nk(self):
        return self.hidden, self.inter

    def flop_per_token_expert(self):
        return 2 * (2 * self.inter * self.hidden + self.hidden * self.inter)

    def local_experts(self, ep):
        assert self.experts % ep == 0, f'{self.name}: {self.experts} experts do not split over EP{ep}'
        return self.experts // ep

    def mean_tokens_per_expert(self, tokens_per_rank, ep):
        """Mean routed tokens per expert when each of `ep` ranks holds `tokens_per_rank` tokens."""
        return tokens_per_rank * ep * self.topk / self.experts


SHAPES = {s.name: s for s in [
    MoEShape('v4pro', hidden=7168, inter=3072, experts=384, topk=6, layers=61),
    MoEShape('v4flash', hidden=4096, inter=2048, experts=256, topk=6, layers=43),
    MoEShape('qcnext', hidden=2048, inter=512, experts=512, topk=10, layers=48),
]}
