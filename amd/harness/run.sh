#!/bin/bash
# Per-GPU runner for the MI300X port (called by amd/harness/job.sh): run.sh <set> [<set> ...]
# Writes $LM_DATA/<set>_<job>_r<rank>.jsonl (+ a copy of the config) and traces to $LM_TRACES/<job>/ (as harness/run.sh).
set -u
cd "$(dirname "$0")/../.." || exit 2
J=${SLURM_JOB_ID:-local}; R=${GPU_RANK:-0}
LM_DATA=${LM_DATA:-$PWD/data}; LM_TRACES=${LM_TRACES:-$LM_DATA/traces}
export LM_OUT=$LM_TRACES/$J; mkdir -p "$LM_OUT" "$LM_DATA"
amd-smi static -g 0 --limit --bus 2>/dev/null | grep -E 'BDF|SOCKET_POWER_LIMIT' | head -3
for s in "$@"; do
  c=cfg/${s}_r$R.txt; out=$LM_DATA/${s}_${J}_r$R
  [ -f "$c" ] || { echo "missing $c (run: make amd-cfg)"; exit 4; }
  cp "$c" "$out.cfg"
  echo "set $s start $(date +%T)"
  case "$s" in
    amd_q*) BIN=./build/amd/schedule;;
    amd_*) BIN=./build/amd/burst;;
    *) echo "set $s has no MI300X binary"; exit 4;;
  esac
  LM_TAG=${s}_r$R $BIN < "$c" > "$out.jsonl" 2> "$out.err"
  echo "set $s exit $? end $(date +%T) rows $(wc -l < "$out.jsonl")"
done
