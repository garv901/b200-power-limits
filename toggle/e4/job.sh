#!/bin/bash
# E4 (toggle study): real-weight decode GEMV (toggle/e4/gemv) and MMA+GEMV co-location with real weights (toggle/e4/schedule_w).
#   sbatch -p priority --time=00:30:00 --gres=gpu:2 -o logs/%j.out toggle/e4/job.sh
set -u
cd "$SLURM_SUBMIT_DIR"
J=${SLURM_JOB_ID:-local}; D=/scratch/garv901/b200pl/data/e4_$J; WD=/scratch/garv901/b200pl/data/e4_weights; mkdir -p "$D"
SKIP_BUS=${SKIP_BUS:-00000000:43}
nvidia-smi --query-gpu=index,pci.bus_id,driver_version,power.limit --format=csv,noheader
mapfile -t GOOD < <(nvidia-smi --query-gpu=index,pci.bus_id --format=csv,noheader | grep -vi "$SKIP_BUS" | cut -d, -f1)
[ ${#GOOD[@]} -eq 0 ] && { echo "no usable GPU"; exit 3; }
echo "GPUs: ${GOOD[*]} -> $D"; date
export CUDA_MODULE_LOADING=EAGER
for r in "${!GOOD[@]}"; do g=${GOOD[$r]}
  ( export CUDA_VISIBLE_DEVICES=$g LM_OUT=$D/traces_g$g; mkdir -p "$LM_OUT"
    ./toggle/e4/gemv "$D/gemv_g$g.csv" "$WD" 6 1.5 2
    python3 toggle/e4/coloc_cfg.py $((r + 1)) > "$D/coloc_g$g.cfg"
    for w in zero rnz file:$WD/bf16_8g.bin; do t=${w%%:*}; [ "$t" = file ] && t=real
      WFILL=$w LM_TAG=e4c_${t}_g$g ./toggle/e4/schedule_w < "$D/coloc_g$g.cfg" > "$D/coloc_${t}_g$g.jsonl" 2> "$D/coloc_${t}_g$g.err"
      echo "coloc $t exit $? rows $(wc -l < "$D/coloc_${t}_g$g.jsonl") $(date +%T)"
    done ) > "$D/log_g$g.txt" 2>&1 &
done
wait; date; tail -n 4 "$D"/log_g*.txt; echo "JOB EXIT"
