#!/bin/bash
# Bit-pattern power study: runs toggle/bitpat on every usable GPU in the allocation (in parallel).
#   sbatch -p priority --time=00:28:00 --gres=gpu:2 -o logs/%j.out toggle/job.sh
# Three runs per GPU, each with passes in forward then reverse cell order:
#   hbm:  read, write, copy x all 20 patterns;  l2: readl2 x 12 patterns;  pcie: h2d, d2h x 8 patterns
set -u
cd "$SLURM_SUBMIT_DIR"
J=${SLURM_JOB_ID:-local}; D=/scratch/garv901/b200pl/data/toggle_$J; mkdir -p "$D"
SKIP_BUS=${SKIP_BUS:-00000000:43}; SEC=${SEC:-5}; WARM=${WARM:-1.5}; PASSES=${PASSES:-2}
nvidia-smi --query-gpu=index,pci.bus_id,driver_version,power.limit,clocks.max.sm,clocks.max.mem --format=csv,noheader
mapfile -t GOOD < <(nvidia-smi --query-gpu=index,pci.bus_id --format=csv,noheader | grep -vi "$SKIP_BUS" | cut -d, -f1)
[ ${#GOOD[@]} -eq 0 ] && { echo "no usable GPU"; exit 3; }
echo "GPUs: ${GOOD[*]} -> $D"; date
L2P=zero,ones,c55,alt4,alt32,alt128,r50,r25,r75,r12,r88,bf16n
PCP=zero,ones,c55,alt32,r50,r12,r88,bf16n
for g in "${GOOD[@]}"; do
  ( export CUDA_VISIBLE_DEVICES=$g
    ./toggle/bitpat "$D/hbm_g$g.csv" $SEC $WARM $PASSES read,write,copy all
    ./toggle/bitpat "$D/l2_g$g.csv" $SEC $WARM $PASSES readl2 $L2P
    ./toggle/bitpat "$D/pcie_g$g.csv" $SEC $WARM $PASSES h2d,d2h $PCP ) > "$D/log_g$g.txt" 2>&1 &
done
wait; date; grep -h -c GB/s "$D"/log_g*.txt; echo "JOB EXIT"
