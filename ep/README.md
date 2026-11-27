# EP power study

Does the power limit make the EP straggler slower in MoE prefill? Is expert parallel (EP) or tensor parallel (TP) prefill slowed more by the cap?
The plan is `plans/ep_straggler.md`. The study has three stages:

| Stage | What | Machine | Result |
|---|---|---|---|
| Smoke and naive | EP harness on synthetic and real V4-Pro expert weights (FP4), rotated straggler, clock probe | cayenne | `results/smoke.md`, `results/naive_v4pro.md` |
| EP4 vs TP4 | MoE only, matched GPU-order rotations | Lor 4x B200 VM | `results/eptp_vm_v4pro.md` |
| v4 | Full DeepSeek-V4-Pro prefill (attention + MoE), production kernels, real trace, EP8 vs TP8 | Lor 8x B200 VM | `v4/RESULTS.md` |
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
| `harness/moe_ep.py` | The EP harness. torchrun, one rank per GPU. |
| `harness/moe_tp.py`, `harness/tp_kernels.py` | The TP harness (same shapes, routing and FLOPs per GPU as EP) and its Triton permute kernels. |
| `harness/real_weights.py` | Real DeepSeek-V4-Pro routed-expert weights from one checkpoint shard. |
| `harness/probe.py`, `harness/probe.cu` | In-kernel SM clock probe on a side stream, with stage marks. Build `libprobe.so` first (Run). |
| `analysis/` | Tables for the naive runs (`naive.py`), cayenne TP vs EP (`tp_vs_ep.py`) and the 4x VM runs (`vm_eptp.py`). |
| `vm/` | Setup and run scripts for the Lor 4x B200 VM (EP4 vs TP4). `mk.py` is a CLI for the Lor sandbox. |
| `v4/` | The v4 stage: `PLAN.md`, `RESULTS.md`, `harness.py` (EP8 / TP8 full pass), `attn/` (V4 attention, see `attn/README.md`), `moe/` (MoE paths G1, M, G2, TPF), `capture/` (real trace, see `capture/README.md`), `analyze.py`. |
| `v4/run_v4.sh`, `v4/run_prof.sh` | The v4 runs on the 8x B200 VM: timed runs (`RUN=`, `ORDER=`, `ONLY=`) and one profiled pass per arm (GPU busy vs wall). |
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

Build the clock probe once (not in git):

```
nvcc -O2 -arch=sm_100a -shared -Xcompiler -fPIC ep/harness/probe.cu -o ep/harness/libprobe.so
```

On cayenne:

```
source ep/env/env.sh
# GPUs by index, without idx1 (bus 43)
sbatch -p main --time=25:00 --gres=gpu:idx3:1,gpu:idx5:1 -o ep/logs/%j.out ep/jobs/smoke.sbatch
```

On a Lor VM: `vm/setup_vm.sh` and `vm/run_vm.sh` (4x B200), or `v4/capture/vm_setup.sh`, `v4/capture/run_capture.sh`, then `v4/run_v4.sh` (8x B200).
The v4 scripts use the paths `/work/v4main` (code and env) and `/work/trace` (captured trace). Change them for another machine.

## Notes

- The node has 8 GPUs and the GPU on bus 43 (Slurm `gpu:idx1`) is broken, so at most 7 GPUs can run. Request GPUs by index.
- DeepEP uses NCCL Gin (GPU-initiated RDMA) by default. Here the Gin setup fails, so `env.sh` sets `EP_DISABLE_GIN=1` (NVLink only).
- Do not run `moe_tp.py` with urand data on cayenne. Two tries put GPUs 9D (`idx4`) and D1 (`idx6`) in an uncorrectable NVLink error and stopped the node.
- `nvml_sampler.py` starts a spawned process. Scripts that use it must have an `if __name__ == '__main__':` guard.
