# Environment for the EP power study. Source it in every job: `source ep/env/env.sh`.
# Venv: ~/venvs/ep-power (built by ep/env/setup.sh). Third-party sources and builds: /scratch/$USER/ep-deps.
export EP_DEPS=/scratch/$USER/ep-deps
export EP_VENV=$HOME/venvs/ep-power
export EP_DATA=/scratch/$USER/b200pl/ep-data
export CUDA_HOME=/usr/local/cuda-13.1
export PATH=$CUDA_HOME/bin:$EP_VENV/bin:$PATH
export VIRTUAL_ENV=$EP_VENV
# elfutils headers (libdw-dev) extracted without root; the runtime libraries are in the system.
export CPATH=$EP_DEPS/sysroot/usr/include${CPATH:+:$CPATH}
export LIBRARY_PATH=$EP_DEPS/sysroot/usr/lib/x86_64-linux-gnu${LIBRARY_PATH:+:$LIBRARY_PATH}
# Broken GPU on this node; the harness refuses to run on it.
export SKIP_BUS=00000000:43
# Single node, NVLink only: skip DeepEP's NCCL Gin (RDMA) setup, which fails here (NET/IB/GIN allgather, job 25306).
export EP_DISABLE_GIN=1
