#!/bin/bash
# Job 2: (a) compressible vs plain HBM buffers, same patterns; (b) 60 s thermal runs (read zero vs read r50, alternating), traced.
#   sbatch -p priority --time=00:28:00 --gres=gpu:2 -o logs/%j.out toggle/job2.sh
set -u
cd "$SLURM_SUBMIT_DIR"
J=${SLURM_JOB_ID:-local}; D=/scratch/garv901/b200pl/data/toggle_$J; mkdir -p "$D"
SKIP_BUS=${SKIP_BUS:-00000000:43}
nvidia-smi --query-gpu=index,pci.bus_id,power.limit --format=csv,noheader
mapfile -t GOOD < <(nvidia-smi --query-gpu=index,pci.bus_id --format=csv,noheader | grep -vi "$SKIP_BUS" | cut -d, -f1)
[ ${#GOOD[@]} -eq 0 ] && { echo "no usable GPU"; exit 3; }
echo "GPUs: ${GOOD[*]} -> $D"; date
P=zero,ones,c55,alt32,alt4k,r50,r12,r88,bf16n
for g in "${GOOD[@]}"; do
  ( export CUDA_VISIBLE_DEVICES=$g
    COMP=1 ./toggle/bitpat2 "$D/comp_g$g.csv" 5 1.5 2 read,write,copy $P
    COMP=0 ./toggle/bitpat2 "$D/plain_g$g.csv" 5 1.5 2 read,write,copy $P
    TRACE="$D/thermal_trace_g$g.csv" ./toggle/bitpat2 "$D/thermal_g$g.csv" 62 2 4 read zero,r50 ) > "$D/log_g$g.txt" 2>&1 &
done
wait; date; echo "JOB EXIT"
