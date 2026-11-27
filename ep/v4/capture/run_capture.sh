#!/bin/bash
# Run the trace capture on the 8x B200 VM (after vm_setup.sh base/refenv/sglenv and download_hf.py), 2026-11-26.
set -euxo pipefail
. /work/refvenv/bin/activate
cd /work/ref/inference
mkdir -p /work/trace
cp /work/capture/prompts.json /work/trace/prompts.json
nvidia-smi --query-gpu=index,name,power.limit,memory.total --format=csv
t0=$(date +%s)
torchrun --nproc-per-node 8 /work/capture/capture.py --ckpt-path /dev/shm/hf --config config.json \
  --tokens /work/capture/token_ids.pt --out /work/trace "$@"
echo "capture wall $(( $(date +%s) - t0 )) s"
python /work/capture/check_trace.py /work/trace --json /work/trace/sanity.json
