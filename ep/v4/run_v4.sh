#!/bin/bash
# Main v4 runs on the 8x B200 VM (after the capture). RUN=name ORDER=fwd|rev bash run_v4.sh
. /work/v4main/env.sh
cd /work/v4main/v4
OUT=/work/v4main/data/${RUN:-v4a}; mkdir -p $OUT
nvidia-smi --query-gpu=index,pci.bus_id,serial,temperature.gpu,power.limit,enforced.power.limit --format=csv,noheader | tee $OUT/gpus.csv
ARMS=("ep G1" "ep M" "ep G2" "tp TPF")
[ "${ORDER:-fwd}" = rev ] && ARMS=("tp TPF" "ep G2" "ep M" "ep G1")
[ -n "${ONLY:-}" ] && ARMS=("$ONLY")
if [ -n "${ARMLIST:-}" ]; then IFS=";" read -ra ARMS <<< "$ARMLIST"; fi
P=29800
for cfg in "${ARMS[@]}"; do
  set -- $cfg
  echo "=== $1 $2 $(date +%T)"
  timeout 3000 torchrun --nproc-per-node 8 --master-port $P harness.py --mode $1 --moe $2 --trace /work/trace --ckpt /dev/shm/hf \
    --layers 61 --datas real,zero --regimes stream,rested --stream-s 12 --repeats 3 --probe-runs 1 --input-layers 4 --weight-layers 16 \
    --seed ${SEED:-0} --out $OUT/$1_$2 2>&1 | grep --line-buffered -E "^\[|Error|error|Traceback" | grep -v TRT-LLM
  echo "rc=${PIPESTATUS[0]}"
  P=$((P + 1))
done
if [ "${DEMO:-1}" = 1 ]; then
  echo "=== demo: zero data with live routing/indexer (EP G1) $(date +%T)"
  timeout 2000 torchrun --nproc-per-node 8 --master-port $P harness.py --mode ep --moe G1 --trace /work/trace --ckpt /dev/shm/hf \
    --layers 61 --datas real,zero --regimes stream --stream-s 12 --repeats 1 --input-layers 4 --weight-layers 16 --no-replay \
    --out $OUT/demo_noreplay_ep_G1 2>&1 | grep --line-buffered -E "^\[|Error|error|Traceback"
fi
cd /work/v4main/v4 && /work/sglvenv/bin/python analyze.py $(ls -d $OUT/*/) > $OUT/tables.md 2>&1
echo "== done $(date +%T)"
