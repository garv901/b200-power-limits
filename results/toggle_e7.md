# E7: can reordering real weights cut HBM toggles? (CPU only, 2026-12-08)

`toggle/e7_weights.py` on Qwen3-8B bf16 (`/scratch/hf/hub/models--Qwen--Qwen3-8B`), all 7 projection matrices of
layers 0, 17 and 35 (21 matrices), first 1024 rows of each. Output: `/scratch/garv901/b200pl/data/e7/qwen3_8b.json`.
Toggle rate = fraction of bits that differ between consecutive 32-byte sectors in memory order (the quantity HBM
power follows, results/toggle.md).

| variant | toggle rate (mean of 21) | model-preserving? |
|---|---|---|
| stored order | 0.356 | n/a |
| input columns randomly permuted (control) | 0.356 | yes |
| input columns sorted by column norm | 0.356 | yes |
| input columns sorted by sign/exponent pattern | 0.356 | yes |
| every row sorted by bit pattern (bound) | 0.178 | **no** |
| fp8 e4m3, one scale per row (toggles per fp8 byte) | 0.419 | n/a (quantized) |
| high byte of bf16 (sign + 7 exponent bits) only | 0.214 | n/a |
| low byte of bf16 (1 exponent + 7 mantissa bits) only | 0.498 | n/a |

- Real weights sit at 0.356, close to the synthetic `bf16n` (0.361) used in the base study, so the base-study
  power numbers for bf16 apply to real checkpoints.
- **No model-preserving column reordering moves the toggle rate** (changes < 0.001, i.e. under 1 W by the base-study
  slope of about 500-600 W per unit toggle rate). The low byte is essentially random (0.498) and sets the floor;
  only the high byte has structure, and neighbouring columns 16 apart are already as similar as any ordering makes
  them. Even a non-preserving sort only halves it. So E7's GPU step was skipped (the plan required a > 10 % drop).
- Quantization is the real lever: fp8 bytes toggle more (0.419 vs 0.356) but there are half as many, so toggle
  energy per weight falls to 0.419 / (2 x 0.356) = 59 % of bf16, not 50 %. Quantization's power saving per weight
  is about 18 % smaller than its byte saving.
