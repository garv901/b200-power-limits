#!/bin/bash
# Per-GPU runner (called by job.sh): run.sh <set> [<set> ...]
# Writes $LM_DATA/<set>_<job>_r<rank>.jsonl (+ a copy of the config) and traces to $LM_TRACES/<job>/.
# Set wa also records NVML instant power every poll to $LM_TRACES/<job>/inst_<job>_r<rank>.csv.
set -u
cd "$(dirname "$0")/.." || exit 2
J=${SLURM_JOB_ID:-local}; R=${GPU_RANK:-0}; PY=${PY:-python3}
LM_DATA=${LM_DATA:-$PWD/data}; LM_TRACES=${LM_TRACES:-$LM_DATA/traces}
export CUDA_MODULE_LOADING=EAGER LM_OUT=$LM_TRACES/$J; mkdir -p "$LM_OUT" "$LM_DATA"
nvidia-smi -i $CUDA_VISIBLE_DEVICES --query-gpu=pci.bus_id,driver_version,temperature.gpu,power.draw,clocks.sm,power.limit --format=csv,noheader
$PY -I harness/nvml.py dump "$LM_DATA/nvml_${J}_r$R.json" > /dev/null
for s in "$@"; do
  c=cfg/${s}_r$R.txt; out=$LM_DATA/${s}_${J}_r$R
  [ -f "$c" ] || { echo "missing $c (run: make cfg)"; exit 4; }
  cp "$c" "$out.cfg"
  SP=""; if [ "$s" = wa ]; then $PY -I harness/nvml.py sample 900 "$LM_OUT/inst_${J}_r$R.csv" & SP=$!; fi
  echo "set $s start $(date +%T)"
  case "$s" in                                                # the binary for each set (kernel/README.md)
    dom*) BIN=clock_domains;;                                 # clock-domain map
    qgabB*) BIN=schedule_ref;;                               # A/B reference: schedule.cu before the GEMV kinds (Makefile)
    q*) BIN=schedule;;                                        # schedule kernel
    ridge_*|below_*) BIN=ridge/ridge;;                        # ridge-point kernel (below_*: results/ridge_below.md)
    belowb*|bx*_ref*) BIN=ridge/producer_variants;;           # phase B of results/ridge_below.md; bx*_ref*: A/B reference rows
    bxring*) BIN=ridge/ring_size;;                            # phase C sets bx<tag>_*
    bxts*) BIN=ridge/tile_timestamps;;
    bxbox*) BIN=ridge/tma_box;;
    bxmp*) BIN=ridge/producer_threads;;
    *) BIN=burst;;                                            # burst kernel (all other sets)
  esac
  BIN=./build/$BIN
  LM_TAG=${s}_r$R $BIN < "$c" > "$out.jsonl" 2> "$out.err"
  echo "set $s exit $? end $(date +%T) rows $(wc -l < "$out.jsonl")"
  if [ "$s" = qz ]; then $PY -I analysis/qz_check.py "$out.jsonl" || { echo "qz smoke FAILED, stopping"; exit 5; }; fi
  [ -n "$SP" ] && kill $SP
done
