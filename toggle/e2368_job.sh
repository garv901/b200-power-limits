#!/bin/bash
# E2 + E3 + E6 + E8 in one allocation (needs >= 3 usable GPUs; ask for 4 because bus 43 is broken).
#   sbatch -p priority --time=00:28:00 --gres=gpu:4 -o logs/%j.out toggle/e2368_job.sh
# good0+good1: E6 NVLink (p2p write and p2p read, 2 passes) first; then good0: E2 (flip k bits per byte, lanes; read+write,
# 3 passes) and good1: E3 (compressibility sweep, plain vs compressible, then ncu DRAM byte counts). good2: E8 heat soak
# (read zero 120 s, read r12 600 s, read zero 300 s; r12 stays under the cap so power can drift with temperature).
set -u
cd "$SLURM_SUBMIT_DIR"
J=${SLURM_JOB_ID:-local}; B=./toggle/build/bitpat_e; NCU=/usr/local/cuda/bin/ncu
SKIP_BUS=${SKIP_BUS:-00000000:43}
nvidia-smi --query-gpu=index,pci.bus_id,power.limit --format=csv,noheader
mapfile -t G < <(nvidia-smi --query-gpu=index,pci.bus_id --format=csv,noheader | grep -vi "$SKIP_BUS" | cut -d, -f1)
echo "usable GPUs: ${G[*]}"; date
[ ${#G[@]} -lt 3 ] && { echo "need 3 usable GPUs, got ${#G[@]}"; exit 3; }
D2=/scratch/garv901/b200pl/data/e2_$J; D3=/scratch/garv901/b200pl/data/e3_$J; D6=/scratch/garv901/b200pl/data/e6_$J; D8=/scratch/garv901/b200pl/data/e8_$J
mkdir -p $D2 $D3 $D6 $D8
nvidia-smi topo -m > $D6/topo.txt 2>&1
# E8 on good2, starts at once
( export CUDA_VISIBLE_DEVICES=${G[2]} NOIDLE=1 TRACE=$D8/trace_zero0.csv
  $B $D8/zero0.csv 120 0.2 1 read zero
  TRACE=$D8/trace_hot.csv $B $D8/hot.csv 600 0.2 1 read r12
  TRACE=$D8/trace_zero1.csv $B $D8/zero1.csv 300 0.2 1 read zero ) > $D8/log.txt 2>&1 &
# E6 on good0+good1, then E2 and E3
( CUDA_VISIBLE_DEVICES=${G[0]},${G[1]} $B $D6/p2p.csv 5 1.5 2 p2pw,p2pr zero,ones,c55,alt32,r12,r88,r50,bf16n ) > $D6/log.txt 2>&1
echo "E6 done"; date
( export CUDA_VISIBLE_DEVICES=${G[0]}
  $B $D2/flip.csv 5 1.5 3 read,write zero,alt32,fk1,fk2,fk3,fk4,fk5,fk6,fk7,fk8,ck1,ck2,ck3,ck4,ck5,ck6,ck7,ck8,ln1,ln4,ln8,ln16,ln8s,ln16s ) > $D2/log.txt 2>&1 &
( export CUDA_VISIBLE_DEVICES=${G[1]}
  P=zero,zl25,zl50,zl75,zl90,lb1,lb2,lb4,lb6,c55,alt32,bf16n,r50
  COMP=0 $B $D3/plain.csv 5 1.5 2 read,write $P
  COMP=1 $B $D3/comp.csv 5 1.5 2 read,write $P
  $NCU --query-metrics > $D3/ncu_metrics.txt 2>&1
  EXTRA=$(grep -oiE '^lts__[a-z0-9_]*(gcomp|compress)[a-z0-9_]*' $D3/ncu_metrics.txt | sort -u | head -12 | sed 's/$/.sum/' | paste -sd, -)
  echo "extra metrics: $EXTRA"
  for c in 0 1; do
    COMP=$c ONESHOT=1 timeout 600 $NCU -k regex:'^(rd|wr|cp)$' --metrics dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum${EXTRA:+,$EXTRA} \
      --csv --print-units base $B $D3/ncu_dummy_$c.csv 1 0 1 read,write $P > $D3/ncu_comp$c.csv 2> $D3/ncu_comp$c.err
    echo "ncu comp=$c exit $?"
  done ) > $D3/log.txt 2>&1 &
wait; date; echo "JOB EXIT"
