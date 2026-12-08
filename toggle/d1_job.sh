#!/bin/bash
# D1: where does the DBI-like GPU-side cost (results/toggle_e2.md) come from? The k sweep (fk1-8 vs ck1-8, plus zero,
# r50, alt32) on paths that include or skip each stage:
#   good0: read (HBM -> SM, the E2 path), pf (HBM -> L2 only), readl2 (L2 -> SM, no HBM link)
#   good1: smem (SM-local shared memory), dsmem (partner SM's shared memory over the SM-to-SM network), h2d (PCIe)
#   good2 + good3: p2pr (GPU 0 kernel reads GPU 1 memory over NVLink); with only 3 usable GPUs it runs on good2 + good0 last
# Each path is its own process and CSV, so a failure in one path does not stop the others.
#   sbatch -p priority --time=00:25:00 --gres=gpu:4 -o logs/%j.out toggle/d1_job.sh
set -u
cd "$SLURM_SUBMIT_DIR"
J=${SLURM_JOB_ID:-local}; B=./toggle/build/bitpat_d1
SKIP_BUS=${SKIP_BUS:-00000000:43}
nvidia-smi --query-gpu=index,pci.bus_id,power.limit --format=csv,noheader
mapfile -t G < <(nvidia-smi --query-gpu=index,pci.bus_id --format=csv,noheader | grep -vi "$SKIP_BUS" | cut -d, -f1)
echo "usable GPUs: ${G[*]}"; date
[ ${#G[@]} -lt 3 ] && { echo "need 3 usable GPUs, got ${#G[@]}"; exit 3; }
D=/scratch/garv901/b200pl/data/d1_$J; mkdir -p $D
P=zero,r50,r50i,bf16n,bf16i,alt32,fk1,fk2,fk3,fk4,fk5,fk6,fk7,fk8,ck1,ck2,ck3,ck4,ck5,ck6,ck7,ck8
run() { local g=$1 op=$2; shift 2; CUDA_VISIBLE_DEVICES=$g $B $D/$op.csv 4 1 2 $op $P > $D/log_$op.txt 2>&1; echo "$op exit $? $(date +%T)"; }
( for op in read pf readl2; do run ${G[0]} $op; done ) &
P0=$!
( for op in smem dsmem h2d; do run ${G[1]} $op; done ) &
if [ ${#G[@]} -ge 4 ]; then run ${G[2]},${G[3]} p2pr & else wait $P0; run ${G[2]},${G[0]} p2pr & fi
wait; date; echo "JOB EXIT"
