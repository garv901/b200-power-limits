#!/bin/bash
# EP vs TP comparison (plans/ep_straggler.md, "TP arm"): for each model, the EP harness and the TP harness on the
# same GPUs, the same configs (grid epcheck: none 1.0 and persistent 1.5, rested and stream), urand and zero.
# Submit from the repo root with named GPUs without the broken one (gpu:idx1), e.g.
#   sbatch -p main --time=50:00 --gres=gpu:idx3:1,gpu:idx5:1,gpu:idx4:1,gpu:idx7:1 -o ep/logs/%j.out ep/jobs/tpcmp.sbatch
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source ep/env/env.sh
source ep/env/gpus.sh
N_REQ=$(echo "${SLURM_JOB_GPUS:-}" | tr , "\n" | grep -c .); [ "$N_GOOD" -eq "$N_REQ" ] || { echo "!! only $N_GOOD of $N_REQ GPUs usable; stop"; exit 3; }
OUT=$EP_DATA/tpcmp/$SLURM_JOB_ID; mkdir -p "$OUT"
REPEATS=${REPEATS:-2}
MODELS=${MODELS:-v4pro v4flash qcnext}
echo "== job=$SLURM_JOB_ID out=$OUT $(git rev-parse --short HEAD) ranks=$N_GOOD repeats=$REPEATS models=$MODELS"
PORT=$((29500 + SLURM_JOB_ID % 1000))
source ep/jobs/lib.sh
for M in $MODELS; do
  for ARM in ep tp; do
    step ${ARM}_$M env CUDA_VISIBLE_DEVICES=$GOOD_GPUS timeout 1200 torchrun --nproc-per-node=$N_GOOD --master-port=$PORT \
      ep/harness/moe_$ARM.py --model $M --grid epcheck --repeats $REPEATS --seed 0 --out $OUT/${ARM}_$M
    PORT=$((PORT + 1))
  done
done
~/venvs/ep-power/bin/python ep/analysis/tp_vs_ep.py $OUT
echo "== done"
