#!/bin/bash
# Job 3: bf16 N(0,0.02) weights in three layouts (interleaved bf16n, byte planes per 4 KiB bf16bp, per 32 B bf16bp32),
# with zero / r50 / alt32 references; plain cudaMalloc and compressible memory. 3 passes each.
#   sbatch -p priority --time=00:20:00 --gres=gpu:2 -o logs/%j.out toggle/job3.sh
set -u
cd "$SLURM_SUBMIT_DIR"
J=${SLURM_JOB_ID:-local}; D=/scratch/garv901/b200pl/data/toggle_$J; mkdir -p "$D"
SKIP_BUS=${SKIP_BUS:-00000000:43}
nvidia-smi --query-gpu=index,pci.bus_id,power.limit --format=csv,noheader
mapfile -t GOOD < <(nvidia-smi --query-gpu=index,pci.bus_id --format=csv,noheader | grep -vi "$SKIP_BUS" | cut -d, -f1)
[ ${#GOOD[@]} -eq 0 ] && { echo "no usable GPU"; exit 3; }
echo "GPUs: ${GOOD[*]} -> $D"; date
P=zero,r50,alt32,bf16n,bf16bp,bf16bp32
for g in "${GOOD[@]}"; do
  ( export CUDA_VISIBLE_DEVICES=$g
    COMP=0 ./toggle/bitpat3 "$D/bfplain_g$g.csv" 5 1.5 3 read,write,copy $P
    COMP=1 ./toggle/bitpat3 "$D/bfcomp_g$g.csv" 5 1.5 3 read,write,copy $P ) > "$D/log_g$g.txt" 2>&1 &
done
wait; date; echo "JOB EXIT"
