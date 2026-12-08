#!/bin/bash
# E4 smoke: gemv bf16 cells (2 s) and 3 co-location rows with real W, on the first usable GPU.
set -u
cd "$SLURM_SUBMIT_DIR"
J=${SLURM_JOB_ID:-local}; D=/scratch/garv901/b200pl/data/e4_$J; WD=/scratch/garv901/b200pl/data/e4_weights; mkdir -p "$D"
g=$(nvidia-smi --query-gpu=index,pci.bus_id --format=csv,noheader | grep -vi 00000000:43 | head -1 | cut -d, -f1)
export CUDA_VISIBLE_DEVICES=$g CUDA_MODULE_LOADING=EAGER LM_OUT=$D/traces; mkdir -p "$LM_OUT"
./toggle/e4/gemv "$D/gemv.csv" "$WD" 2 0.5 1 bf16:zero,bf16:rand,bf16:real
python3 toggle/e4/coloc_cfg.py 1 | head -3 > "$D/c.cfg"
WFILL=file:$WD/bf16_8g.bin LM_TAG=smoke ./toggle/e4/schedule_w < "$D/c.cfg" > "$D/c.jsonl" 2> "$D/c.err"; echo "sched exit $?"; cat "$D/c.err" | tail -3
python3 -c "
import json
for l in open('$D/c.jsonl'): r=json.loads(l); print(r['arm'], r['data'], r['total_ms'], r['energy_J'], r['ph_clk_med'], r['reset_ok'])"
