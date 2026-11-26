#!/bin/bash
# Matched EP4 vs TP4 v4pro on one Lor 4x B200 VM (2026-11-26). Code in /work/code (= repo ep/), data in /work/data.
# Stage 0: env + NVLink + all-reduce check; stage 1: TP urand guard (30 s); stage 2: 4 GPU-order rotations, each an EP
# block then a TP block (urand, zero; EP also real weights in rotation 0); stage 3: probe blocks; stage 4: no-attention blocks.
set -uo pipefail
. /work/venv/bin/activate
export CUDA_HOME=/usr/local/cuda PATH=/usr/local/cuda/bin:$PATH EP_DISABLE_GIN=1 PYTHONUNBUFFERED=1
cd /work/code
OUT=/work/data/${RUN:-vm1}; mkdir -p $OUT
SHARD=$(ls /work/hf/model-00032-of-00064.safetensors 2>/dev/null || true)
step() { local n=$1; shift; echo "== $n $(date +%T)"; "$@" > $OUT/$n.log 2>&1; local rc=$?; grep -E '^\[[0-9:]+\]|^(ok|allreduce)' $OUT/$n.log | tail -40; echo "rc=$rc"; [ $rc -eq 0 ] || { grep -E 'Error|error|NVLink|Xid' $OUT/$n.log | sort | uniq -c | sort -rn | head; nvidia-smi --query-gpu=index,pci.bus_id,power.draw --format=csv,noheader; exit $rc; }; }
nvidia-smi --query-gpu=index,pci.bus_id,serial,temperature.gpu,power.limit,enforced.power.limit,clocks.max.sm --format=csv,noheader | tee $OUT/gpus.csv
nvidia-smi nvlink -s | head -20 > $OUT/nvlink.txt; head -6 $OUT/nvlink.txt
P=29500
TR="torchrun --nproc-per-node=4"
COMMON="--model v4pro --grid epcheck --regimes rested,stream --stream-s 8 --wfmt fp4"
if [ "${SKIP0:-0}" != 1 ]; then
step allreduce $TR --master-port=$((P++)) smoke/smoke_allreduce.py --seconds 20
step tp_guard $TR --master-port=$((P++)) harness/moe_tp.py --model v4pro --grid single --skew none --imb 1.0 --regimes stream --stream-s 30 --wfmt fp4 --out $OUT/tp_guard
fi
for ROT in 0,1,2,3 1,2,3,0 2,3,0,1 3,0,1,2; do
  R=${ROT//,/}
  DATAS=urand,zero; [ "$R" = 0123 ] && [ -n "$SHARD" ] && DATAS=urand,zero,real
  step ep_rot$R env CUDA_VISIBLE_DEVICES=$ROT $TR --master-port=$((P++)) harness/moe_ep.py $COMMON --repeats 2 --datas $DATAS --real-shard "$SHARD" --real-layer 30 --out $OUT/ep_rot$R
  step tp_rot$R env CUDA_VISIBLE_DEVICES=$ROT $TR --master-port=$((P++)) harness/moe_tp.py $COMMON --repeats 2 --out $OUT/tp_rot$R
done
step ep_probe $TR --master-port=$((P++)) harness/moe_ep.py $COMMON --repeats 1 --probe 1 --out $OUT/ep_probe
step tp_probe $TR --master-port=$((P++)) harness/moe_tp.py $COMMON --repeats 1 --probe 1 --out $OUT/tp_probe
step ep_noattn $TR --master-port=$((P++)) harness/moe_ep.py $COMMON --repeats 2 --no-attn --out $OUT/ep_noattn
step tp_noattn $TR --master-port=$((P++)) harness/moe_tp.py $COMMON --repeats 2 --no-attn --out $OUT/tp_noattn
echo "== done $(date +%T)"
