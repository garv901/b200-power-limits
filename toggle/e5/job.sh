#!/bin/bash
# E5 stage breakdown. Submit from ~/b200pl-toggle:
#   sbatch -p priority --time=00:15:00 --gres=gpu:2 -o logs/%j.out toggle/e5/job.sh
# 1. toggle/e5/e5 on every usable GPU (3 passes, forward/reverse); 2. on the first GPU, ncu dram bytes for one launch per path.
set -u
cd "$SLURM_SUBMIT_DIR"
J=${SLURM_JOB_ID:-local}; D=/scratch/garv901/b200pl/data/e5_$J; mkdir -p "$D"
SKIP_BUS=${SKIP_BUS:-00000000:43}; PASSES=${PASSES:-3}
nvidia-smi --query-gpu=index,pci.bus_id,driver_version,power.limit --format=csv,noheader
mapfile -t GOOD < <(nvidia-smi --query-gpu=index,pci.bus_id --format=csv,noheader | grep -vi "$SKIP_BUS" | cut -d, -f1)
[ ${#GOOD[@]} -eq 0 ] && { echo "no usable GPU"; exit 3; }
echo "GPUs: ${GOOD[*]} -> $D"; date
for g in "${GOOD[@]}"; do
  CUDA_VISIBLE_DEVICES=$g ./toggle/e5/e5 "$D/e5_g$g.csv" 5 1.5 $PASSES > "$D/log_g$g.txt" 2>&1 &
done
wait; date
export CUDA_VISIBLE_DEVICES=${GOOD[0]}
for path in pf tma ldg ldg37 ldg148; do
  case $path in pf) K=pf;; tma) K=tma;; ldg) K=rd;; *) K=rd4;; esac
  for pat in zero r50; do
    timeout 120 /usr/local/cuda/bin/ncu --clock-control none -k "regex:^${K}\$" --launch-skip 1 --launch-count 1 \
      --metrics dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum,gpu__time_duration.sum,sm__cycles_active.avg \
      ./toggle/e5/e5 --once $path $pat > "$D/ncu_${path}_$pat.txt" 2>&1; echo "ncu $path $pat exit $?"
  done
done
date; echo "JOB EXIT"
