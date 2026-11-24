#!/bin/bash
# Smoke job, all GPUs of the allocation: DeepEP test, NVML call rate, harness check of each model, short runs.
# Submit from the repo root with named GPUs that exclude the broken one (gpu:idx1), e.g.
#   sbatch -p main --time=25:00 --gres=gpu:idx3:1,gpu:idx5:1,gpu:idx6:1,gpu:idx7:1 -o ep/logs/%j.out ep/jobs/smoke4.sbatch
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source ep/env/env.sh
source ep/env/gpus.sh
OUT=$EP_DATA/smoke4/$SLURM_JOB_ID; mkdir -p "$OUT"
echo "== job=$SLURM_JOB_ID out=$OUT $(git rev-parse --short HEAD) EP_DISABLE_GIN=$EP_DISABLE_GIN ranks=$N_GOOD"
G0=${GOOD_GPUS%%,*}
PORT=$((29500 + SLURM_JOB_ID % 1000))
run() { echo "== $1"; local t=$SECONDS; shift; "$@" 2>&1 | grep -vE "^W1|^\s*$" | grep -vE "^\[rank[0-9]\]:\s+\^" | tail -40; echo "rc=${PIPESTATUS[0]} ($((SECONDS-t)) s)"; }

run "deepep test" env CUDA_VISIBLE_DEVICES=$GOOD_GPUS MASTER_PORT=$PORT timeout 600 python $EP_DEPS/DeepEP/tests/ep/test_ep.py \
  --num-processes $N_GOOD --test-first-only --num-tokens 4096 --hidden 7168 --num-topk 6 --num-experts 384
run "nvml rate" env CUDA_VISIBLE_DEVICES=$G0 python ep/smoke/smoke_nvml_rate.py
for M in v4pro v4flash qcnext; do
  run "check $M" env CUDA_VISIBLE_DEVICES=$GOOD_GPUS timeout 600 torchrun --nproc-per-node=$N_GOOD --master-port=$((PORT+1)) \
    ep/harness/moe_ep.py --model $M --check --out $OUT/check_$M
done
run "short run v4pro (smoke grid)" env CUDA_VISIBLE_DEVICES=$GOOD_GPUS timeout 900 torchrun --nproc-per-node=$N_GOOD --master-port=$((PORT+2)) \
  ep/harness/moe_ep.py --model v4pro --grid smoke --stream-s 4 --rested-passes 2 --out $OUT/run_v4pro
for M in v4flash qcnext; do
  run "short run $M (persistent 1.5, stream)" env CUDA_VISIBLE_DEVICES=$GOOD_GPUS timeout 600 torchrun --nproc-per-node=$N_GOOD --master-port=$((PORT+3)) \
    ep/harness/moe_ep.py --model $M --grid single --skew persistent --imb 1.5 --regimes stream --stream-s 4 --out $OUT/run_$M
done
echo "== done"
