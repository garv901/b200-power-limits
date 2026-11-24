# EP power study

Does the power limit make the EP straggler slower in MoE prefill? The plan is `plans/ep_straggler.md`.
This folder holds all code of the study. Nothing outside `ep/` and `plans/ep_straggler.md` changes.

## Layout

| Path | Contents |
|---|---|
| `env/setup.sh` | Builds the environment from scratch: venv `~/venvs/ep-power`, DeepGEMM and DeepEP at fixed commits, FlashInfer. No root. |
| `env/env.sh` | Source in every job. Paths, CUDA 13.1, `EP_DISABLE_GIN=1`, `SKIP_BUS`. |
| `env/gpus.sh` | Source in a job. Prints the GPUs and exports `GOOD_GPUS` / `N_GOOD` without the broken GPU. |
| `harness/shapes.py` | MoE shapes of DeepSeek-V4-Pro, DeepSeek-V4-Flash, Qwen3-Coder-Next. |
| `harness/routing.py` | Routing tables with a set imbalance: skew none, persistent, rotating. |
| `harness/experts.py` | DeepGEMM FP8 m-grouped GEMM (contiguous layout), expert weights. |
| `harness/act_quant.py` | Triton kernel: SwiGLU and FP8 cast in one pass. |
| `harness/nvml_sampler.py` | NVML sampler in a separate process: SM clock, power, clock reasons, energy, power-violation time. |
| `harness/moe_ep.py` | The harness. torchrun, one rank per GPU. |
| `smoke/` | Smoke tests of each part. |
| `jobs/` | Slurm scripts. |
| `results/` | Results, one file per question, with the job numbers. |
| `logs/` | Slurm logs (not in git). |

Data goes to `$EP_DATA` = `/scratch/$USER/b200pl/ep-data/<stage>/<job>/`.

## Versions

| Part | Version |
|---|---|
| torch | 2.13.0+cu130 |
| CUDA toolkit (JIT) | 13.1 |
| NCCL | 2.32.6 (torch pins 2.29.7; DeepEP needs 2.32.3 or later, so the pin is overridden) |
| DeepGEMM | 2.8.2, commit 5081f85 |
| DeepEP | 2.5.0, commit f6aa38f |
| FlashInfer | 0.7.0.post1 |
| Driver | 620.70.06 |

## Run

```
source ep/env/env.sh
# GPUs by index, without idx1 (bus 43)
sbatch -p main --time=25:00 --gres=gpu:idx3:1,gpu:idx5:1 -o ep/logs/%j.out ep/jobs/smoke.sbatch
```

## Notes

- The node has 8 GPUs and the GPU on bus 43 (Slurm `gpu:idx1`) is broken, so at most 7 GPUs can run. Request GPUs by index.
- DeepEP uses NCCL Gin (GPU-initiated RDMA) by default. Here the Gin setup fails, so `env.sh` sets `EP_DISABLE_GIN=1` (NVLink only).
- `nvml_sampler.py` starts a spawned process. Scripts that use it must have an `if __name__ == '__main__':` guard.
