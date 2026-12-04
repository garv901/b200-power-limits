#!/bin/bash
# Slurm entry for the MI300X port (submit from the repo root), for example on the AMD HPC Fund cluster:
#   mkdir -p logs && sbatch -p mi3001x -N 1 -n 16 -t 00:30:00 -o logs/%j.out amd/harness/job.sh amd_smoke
# Runs amd/harness/run.sh once per GPU of the node, in parallel, with GPU_RANK set (rank r reads cfg/<set>_r<r>.txt).
set -u
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}" && [ -f amd/harness/run.sh ] || { echo "submit from the repo root"; exit 2; }
hostname; amd-smi metric -g 0 --power --clock 2>/dev/null | grep -E 'SOCKET_POWER|GFX_0|CLK:' | head -4
NG=$(amd-smi list 2>/dev/null | grep -c '^GPU:'); [ "$NG" -ge 1 ] || { echo "no GPU"; exit 3; }
echo "GPUs: $NG"; date
mkdir -p logs
for r in $(seq 0 $((NG - 1))); do
  ( export HIP_VISIBLE_DEVICES=$r GPU_RANK=${RANK_OFFSET:-0}; GPU_RANK=$((GPU_RANK + r)); export GPU_RANK
    bash amd/harness/run.sh "$@" > logs/${SLURM_JOB_ID}_r$GPU_RANK.log 2>&1 ) &
done
wait; echo "JOB EXIT"; date
