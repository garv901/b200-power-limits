#!/bin/bash
#SBATCH -J attn-val
#SBATCH -p priority
#SBATCH --gres=gpu:idx7:1
#SBATCH --time=00:30:00
#SBATCH -o /home/garv901/b200pl-ep/ep/v4/attn/results/val_%j.log
cd /home/garv901/b200pl-ep/ep/v4/attn
PY=/scratch/garv901/scenhunt/sgl/bin/python
export PYTHONWARNINGS=ignore
nvidia-smi --query-gpu=index,name,power.limit,clocks.max.sm --format=csv
$PY check_numerics.py 10 16384 2 4 8
$PY check_numerics.py 11 16384 2 4 8
$PY bench.py 10
$PY bench.py 11
$PY bench.py 10 --tp 8 --nprompts 8
$PY bench.py 11 --tp 8 --nprompts 8
