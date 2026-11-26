#!/bin/bash
# Naive EP4 v4pro smoke (2026-11-26): FP4 experts check, real-weight load, in-kernel clock probe, short harness run.
#   sbatch -p priority --time=30:00 --gres=gpu:idx0:1,gpu:idx2:1,gpu:idx3:1,gpu:idx5:1 -o ep/logs/%j.out ep/jobs/naive_smoke.sbatch
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source ep/env/env.sh
source ep/env/gpus.sh
N_REQ=$(echo "${SLURM_JOB_GPUS:-}" | tr , "\n" | grep -c .); [ "$N_GOOD" -eq "$N_REQ" ] || { echo "!! only $N_GOOD of $N_REQ GPUs usable; stop"; exit 3; }
OUT=$EP_DATA/naive_smoke/$SLURM_JOB_ID; mkdir -p "$OUT"
source ep/jobs/lib.sh
SHARD=/scratch/hf/hub/models--deepseek-ai--DeepSeek-V4-Pro/snapshots/b5968e9190ef611bbf34a7229255be88a0e937c1/model-00032-of-00064.safetensors
echo "== job=$SLURM_JOB_ID out=$OUT $(git rev-parse --short HEAD) ranks=$N_GOOD"
PORT=$((29500 + SLURM_JOB_ID % 1000))
step fp4 env CUDA_VISIBLE_DEVICES=${GOOD_GPUS%%,*} timeout 600 python ep/smoke/smoke_fp4.py --shard $SHARD --layer 30
cp $OUT/logs/fp4.log $OUT/fp4.txt
step subcap env CUDA_VISIBLE_DEVICES=${GOOD_GPUS%%,*} timeout 900 python ep/smoke/subcap.py
cp $OUT/logs/subcap.log $OUT/subcap.txt
step ep_short env CUDA_VISIBLE_DEVICES=$GOOD_GPUS timeout 900 torchrun --nproc-per-node=$N_GOOD --master-port=$PORT \
  ep/harness/moe_ep.py --model v4pro --grid single --skew none --imb 1.0 --regimes rested,stream --stream-s 4 --repeats 1 \
  --wfmt fp4 --probe 1 --datas urand,zero,real --real-shard $SHARD --real-layer 30 --out $OUT/ep_short
echo "== done"
