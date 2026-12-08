#!/bin/bash
# E1: repeat the base study (jobs 28410/28411) on every usable board in the allocation, in parallel.
#   sbatch -p priority --time=00:28:00 --gres=gpu:4 -o logs/%j.out toggle/e1_job.sh
set -u
cd "$SLURM_SUBMIT_DIR"
J=${SLURM_JOB_ID:-local}; D=/scratch/garv901/b200pl/data/e1_$J; mkdir -p "$D"
SKIP_BUS=${SKIP_BUS:-00000000:43}
nvidia-smi --query-gpu=index,pci.bus_id,driver_version,power.limit --format=csv,noheader
mapfile -t GOOD < <(nvidia-smi --query-gpu=index,pci.bus_id --format=csv,noheader | grep -vi "$SKIP_BUS" | cut -d, -f1)
[ ${#GOOD[@]} -eq 0 ] && { echo "no usable GPU"; exit 3; }
echo "GPUs: ${GOOD[*]} -> $D"; date
HP=zero,ones,c55,alt4,alt16,alt32,alt64,alt128,alt4k,r50,r25,r75,r12,r88,r06,r94,bf16n
L2P=zero,ones,c55,alt32,r50,r12,r88,bf16n
PCP=zero,ones,alt32,r50,bf16n
CP=zero,c55,alt32,alt4k,r50,bf16n
for g in "${GOOD[@]}"; do
  ( export CUDA_VISIBLE_DEVICES=$g
    ./toggle/bitpat "$D/hbm_g$g.csv" 5 1.5 2 read,write,copy $HP
    ./toggle/bitpat "$D/l2_g$g.csv" 5 1.5 2 readl2 $L2P
    ./toggle/bitpat "$D/pcie_g$g.csv" 5 1.5 2 h2d,d2h $PCP
    COMP=1 ./toggle/bitpat "$D/comp_g$g.csv" 5 1.5 2 read,write,copy $CP ) > "$D/log_g$g.txt" 2>&1 &
done
wait; date; echo "JOB EXIT"
