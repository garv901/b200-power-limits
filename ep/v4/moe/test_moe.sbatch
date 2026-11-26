#!/bin/bash
# EP MoE paths check on cayenne (EP only; no TP on cayenne). sbatch -p main --time=30:00 --gres=gpu:idx0:1,gpu:idx2:1,gpu:idx3:1,gpu:idx5:1 -o ep/v4/logs/%j.out ep/v4/moe/test_moe.sbatch
set -uo pipefail
source /home/garv901/thermal-power-cap/study/megamoe/jobs/env.sh
export DG_JIT_CACHE_DIR=/scratch/garv901/v4cache/dg TILELANG_CACHE_DIR=/scratch/garv901/v4cache/tilelang EP_JIT_CACHE_DIR=/scratch/garv901/v4cache/ep TRITON_CACHE_DIR=/scratch/garv901/v4cache/triton FLASHINFER_WORKSPACE_BASE=/scratch/garv901/v4cache
nvidia-smi --query-gpu=index,pci.bus_id --format=csv,noheader
nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader | grep -qi 00000000:43 && { echo "!! bus 43 allocated; stop"; exit 3; }
CK=$(ls -d /scratch/hf/hub/models--deepseek-ai--DeepSeek-V4-Pro/snapshots/*)
cd ep/v4/moe
timeout 1500 $PY test_moe.py --ckpt $CK --layer 30 --ep 4 --paths ${PATHS:-G1,M,G2} --tokens 16384 --port $((20000 + SLURM_JOB_ID % 10000)) 2>&1 | grep -v -i warn
echo "exit ${PIPESTATUS[0]}"
