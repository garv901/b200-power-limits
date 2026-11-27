#!/bin/bash
# GPU-busy vs wall profile for each arm (one profiled pass per data mode after 6 s of streaming).
. /work/v4main/env.sh
cd /work/v4main/v4
OUT=/work/v4main/data/${RUN:-v4prof}; mkdir -p $OUT
P=29900
for cfg in "tp TPF" "ep M" "ep G1" "ep G2"; do
  set -- $cfg
  echo "=== $1 $2 $(date +%T)"
  timeout 2400 torchrun --nproc-per-node 8 --master-port $P harness.py --mode $1 --moe $2 --trace /work/trace --ckpt /dev/shm/hf \
    --layers 61 --datas real,zero --repeats 0 --profile-runs 1 --input-layers 4 --weight-layers 16 --out $OUT/$1_$2 2>&1 \
    | grep --line-buffered -E "^\[.*(profile|mem after|modules built)|Error|Traceback"
  P=$((P + 1))
done
echo "== done $(date +%T)"
