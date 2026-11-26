#!/bin/bash
# Naive EP4 v4pro (2026-11-26): FP4 experts, urand / zero / real expert weights, balanced and persistent 1.5 skew,
# stream and rested. The persistent straggler (rank 0) is rotated over the 4 physical GPUs (4 blocks, probe off).
# Then one probe block (true SM clock per stage; the probe perturbs the timing, so its times are not headline)
# and one block without attention (MoE only).
#   sbatch -p main --time=55:00 --gres=gpu:idx0:1,gpu:idx2:1,gpu:idx3:1,gpu:idx5:1 -o ep/logs/%j.out ep/jobs/naive_main.sbatch
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source ep/env/env.sh
source ep/env/gpus.sh
N_REQ=$(echo "${SLURM_JOB_GPUS:-}" | tr , "\n" | grep -c .); [ "$N_GOOD" -eq "$N_REQ" ] && [ "$N_GOOD" -eq 4 ] || { echo "!! need 4 usable GPUs; stop"; exit 3; }
OUT=$EP_DATA/naive/$SLURM_JOB_ID; mkdir -p "$OUT"
source ep/jobs/lib.sh
SHARD=/scratch/hf/hub/models--deepseek-ai--DeepSeek-V4-Pro/snapshots/b5968e9190ef611bbf34a7229255be88a0e937c1/model-00032-of-00064.safetensors
REP=${REP:-2}
echo "== job=$SLURM_JOB_ID out=$OUT $(git rev-parse --short HEAD) ranks=$N_GOOD"
nvidia-smi --query-gpu=index,pci.bus_id,serial,temperature.gpu,power.limit,enforced.power.limit --format=csv,noheader | tee $OUT/gpus.csv
PORT=$((29500 + SLURM_JOB_ID % 1000))
COMMON="--model v4pro --grid epcheck --regimes rested,stream --stream-s 8 --wfmt fp4 --datas urand,zero,real --real-shard $SHARD --real-layer 30"
for ROT in 0,1,2,3 1,2,3,0 2,3,0,1 3,0,1,2; do
  step rot${ROT//,/} env CUDA_VISIBLE_DEVICES=$ROT timeout 1200 torchrun --nproc-per-node=4 --master-port=$PORT \
    ep/harness/moe_ep.py $COMMON --repeats $REP --seed 0 --out $OUT/rot${ROT//,/}
  PORT=$((PORT + 1))
done
step probe env CUDA_VISIBLE_DEVICES=0,1,2,3 timeout 1200 torchrun --nproc-per-node=4 --master-port=$PORT \
  ep/harness/moe_ep.py $COMMON --repeats 1 --probe 1 --seed 0 --out $OUT/probe
PORT=$((PORT + 1))
step noattn env CUDA_VISIBLE_DEVICES=0,1,2,3 timeout 1200 torchrun --nproc-per-node=4 --master-port=$PORT \
  ep/harness/moe_ep.py $COMMON --repeats $REP --no-attn --seed 0 --out $OUT/noattn
echo "== done"
