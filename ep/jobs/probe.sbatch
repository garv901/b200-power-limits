#!/bin/bash
# Repro probe for the NVLink fault of job 25338 (TP v4pro, persistent 1.5): a short NCCL all-reduce stress, then the
# TP v4pro config that failed (urand and zero, 30 s streams). Stops at the first failure.
#   sbatch -p priority --time=12:00 --gres=gpu:idx3:1,gpu:idx4:1,gpu:idx5:1,gpu:idx7:1 -o ep/logs/%j.out ep/jobs/probe.sbatch
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source ep/env/env.sh
source ep/env/gpus.sh
N_REQ=$(echo "${SLURM_JOB_GPUS:-}" | tr , "\n" | grep -c .); [ "$N_GOOD" -eq "$N_REQ" ] || { echo "!! only $N_GOOD of $N_REQ GPUs usable; stop"; exit 3; }
OUT=$EP_DATA/probe/$SLURM_JOB_ID; mkdir -p "$OUT"
source ep/jobs/lib.sh
echo "== job=$SLURM_JOB_ID out=$OUT $(git rev-parse --short HEAD) ranks=$N_GOOD"
PORT=$((29500 + SLURM_JOB_ID % 1000))
TR="env CUDA_VISIBLE_DEVICES=$GOOD_GPUS timeout 400 torchrun --nproc-per-node=$N_GOOD"
step allreduce $TR --master-port=$PORT ep/smoke/smoke_allreduce.py --seconds 45
step tp_v4pro $TR --master-port=$((PORT + 1)) ep/harness/moe_tp.py --model v4pro --grid single --skew persistent --imb 1.5 \
  --regimes stream --stream-s 30 --out $OUT/tp_v4pro
echo "== done"
