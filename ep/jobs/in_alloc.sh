#!/bin/bash
# Run a command inside an existing allocation with the EP env and the good GPUs.
#   ep/jobs/in_alloc.sh <jobid> <command...>     (from the repo root)
# Inside the command, $GOOD_GPUS, $N_GOOD, $PORT are set.
JOB=$1; shift
srun --jobid=$JOB --overlap -n1 bash -c "cd $(pwd) && source ep/env/env.sh && source ep/env/gpus.sh >/dev/null && export PORT=\$((29500 + RANDOM % 1000)) && $*"
