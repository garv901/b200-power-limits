#!/bin/bash
# 1 GPU: urand vs zero expert GEMM cycles at full and reduced SM counts (ep/smoke/subcap.py).
#   sbatch -p main --time=20:00 --gres=gpu:idx3:1 -o ep/logs/%j.out ep/jobs/subcap.sbatch
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source ep/env/env.sh
source ep/env/gpus.sh
[ "$N_GOOD" -eq 1 ] || { echo "!! bad GPU"; exit 3; }
OUT=$EP_DATA/subcap/$SLURM_JOB_ID; mkdir -p "$OUT"
source ep/jobs/lib.sh
step subcap timeout 1000 python ep/smoke/subcap.py
cp $OUT/logs/subcap.log $OUT/subcap.txt; grep -v Warn $OUT/subcap.txt
