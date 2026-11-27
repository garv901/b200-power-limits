#!/bin/bash
#SBATCH -J attn-chunk
#SBATCH -p main
#SBATCH --gres=gpu:idx3:1
#SBATCH --time=00:40:00
#SBATCH -o /home/garv901/b200pl-ep/ep/v4/attn/results/chunk_%j.log
cd /home/garv901/b200pl-ep/ep/v4/attn
PY=/scratch/garv901/scenhunt/sgl/bin/python
export PYTHONWARNINGS=ignore
nvidia-smi --query-gpu=index,name,power.limit,clocks.max.sm --format=csv
$PY smoke.py 10 16384
$PY check_chunk.py 10 --out results/chunk_L10_$SLURM_JOB_ID.json
$PY check_chunk.py 11 --out results/chunk_L11_$SLURM_JOB_ID.json
