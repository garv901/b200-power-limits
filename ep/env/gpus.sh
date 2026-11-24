# Source inside a Slurm job: prints the job's GPUs and exports GOOD_GPUS (job-local indices
# without the GPU on bus $SKIP_BUS) and N_GOOD.
nvidia-smi --query-gpu=index,pci.bus_id,name,temperature.gpu,power.draw,clocks.sm,power.limit --format=csv,noheader
mapfile -t _GOOD < <(nvidia-smi --query-gpu=index,pci.bus_id --format=csv,noheader | { if [ -n "${SKIP_BUS:-}" ]; then grep -vi "$SKIP_BUS"; else cat; fi; } | cut -d, -f1)
export GOOD_GPUS=$(IFS=,; echo "${_GOOD[*]}")
export N_GOOD=${#_GOOD[@]}
echo "good GPUs (job-local): $GOOD_GPUS (n=$N_GOOD); slurm: ${SLURM_JOB_GPUS:-?} ${CUDA_VISIBLE_DEVICES:-}"
