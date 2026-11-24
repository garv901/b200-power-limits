#!/bin/bash
# Smoke job: environment, DeepGEMM grouped GEMM, FlashInfer prefill, DeepEP dispatch/combine on 2 GPUs.
# Submit from the repo root: sbatch -p main --time=25:00 --gres=gpu:2 -o ep/logs/%j.out ep/jobs/smoke.sbatch
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source ep/env/env.sh
source ep/env/gpus.sh
OUT=$EP_DATA/smoke/$SLURM_JOB_ID; mkdir -p "$OUT"
echo "== env  job=$SLURM_JOB_ID out=$OUT  $(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=driver_version,vbios_version --format=csv,noheader | head -1
nvidia-smi topo -m
uv pip list 2>/dev/null | grep -iE "^torch |nccl|deep|flashinfer"
G0=${GOOD_GPUS%%,*}
CUDA_VISIBLE_DEVICES=$G0 NCCL_DEBUG=VERSION python - <<'PY'
import torch, torch.distributed as dist, os
os.environ.update(MASTER_ADDR='127.0.0.1', MASTER_PORT=str(29000 + int(os.environ['SLURM_JOB_ID']) % 1000))
dist.init_process_group('nccl', rank=0, world_size=1, device_id=torch.device('cuda:0'))
x = torch.ones(1, device='cuda'); dist.all_reduce(x); print('nccl runtime ok', torch.cuda.nccl.version(), x.item())
dist.destroy_process_group()
PY

echo "== deepgemm"; t=$SECONDS
CUDA_VISIBLE_DEVICES=$G0 python ep/smoke/smoke_deepgemm.py $OUT/deepgemm.json; echo "rc=$? ($((SECONDS-t)) s)"

echo "== flashinfer"; t=$SECONDS
CUDA_VISIBLE_DEVICES=$G0 python ep/smoke/smoke_flashinfer.py $OUT/flashinfer.json; echo "rc=$? ($((SECONDS-t)) s)"

echo "== deepep (2 ranks)"; t=$SECONDS
if [ "$N_GOOD" -ge 2 ]; then
  CUDA_VISIBLE_DEVICES=$GOOD_GPUS MASTER_PORT=$((30000 + SLURM_JOB_ID % 1000)) \
    timeout 600 python $EP_DEPS/DeepEP/tests/ep/test_ep.py --num-processes 2 --test-first-only \
      --num-tokens 4096 --hidden 7168 --num-topk 6 --num-experts 384 2>&1 | tail -60
  echo "rc=${PIPESTATUS[0]} ($((SECONDS-t)) s)"
else
  echo "SKIPPED: fewer than 2 good GPUs"
fi
echo "== done"
