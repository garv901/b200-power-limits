#!/bin/bash
# Lor 8x B200 VM (nvidia/cuda:13.1.0-devel-ubuntu24.04, root) setup for the V4-Pro trace capture, 2026-11-26.
#   vm_setup.sh base      apt + uv + /work/hfvenv (huggingface_hub)
#   vm_setup.sh download  full deepseek-ai/DeepSeek-V4-Pro -> /work/hf (865 GB) ; inference/ + encoding/ -> /work/ref
#   vm_setup.sh refenv    /work/refvenv: DeepSeek reference inference requirements (torch 2.10.0+cu130, ...)
#   vm_setup.sh sglenv    /work/sglvenv: python3 -m venv + pip install sglang==0.5.23 (production stack for the harness)
#   vm_setup.sh convert   8 parallel convert_ranks.py -> /work/v4conv/model{r}-mp8.safetensors
set -euxo pipefail
export DEBIAN_FRONTEND=noninteractive PATH=$HOME/.local/bin:$PATH
REV=b5968e9190ef611bbf34a7229255be88a0e937c1   # HF snapshot of deepseek-ai/DeepSeek-V4-Pro seen on 2026-11-26
case "$1" in
base)
  apt-get update -q
  apt-get install -yq git curl python3 python3-dev python3-venv python3-pip pciutils tmux htop > /dev/null
  curl -LsSf https://astral.sh/uv/install.sh | sh
  uv venv -q -p 3.12 /work/hfvenv
  uv pip install -q -p /work/hfvenv "huggingface_hub[hf_xet]" hf_transfer
  ;;
download)
  . /work/hfvenv/bin/activate
  export HF_XET_HIGH_PERFORMANCE=1 HF_HUB_ENABLE_HF_TRANSFER=1
  hf download deepseek-ai/DeepSeek-V4-Pro --revision $REV --local-dir /work/hf --max-workers 32  # unused (512 GB disk), see convert_stream.py
  mkdir -p /work/ref && cp -r /work/hf/inference /work/hf/encoding /work/ref/
  du -sh /work/hf; ls /work/hf/*.safetensors | wc -l
  ;;
refenv)
  uv venv -q --clear -p 3.12 /work/refvenv
  . /work/refvenv/bin/activate
  uv pip install -q --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cu130 \
    "torch==2.10.0+cu130" "transformers>=5.0.0" "safetensors>=0.7.0" "tilelang==0.1.8" "apache-tvm-ffi==0.1.8.post2" tqdm numpy ninja packaging wheel setuptools psutil
  rm -rf /work/deps/fht && mkdir -p /work/deps && git clone -q https://github.com/Dao-AILab/fast-hadamard-transform /work/deps/fht
  cd /work/deps/fht && git checkout -q e7706faf8d1c3b9f241e36860640ad1dac644ede
  FAST_HADAMARD_TRANSFORM_FORCE_BUILD=TRUE MAX_JOBS=32 CUDA_HOME=/usr/local/cuda uv pip install -q --no-build-isolation .
  python -c "import torch, transformers, safetensors, tilelang, fast_hadamard_transform; print('refenv ok', torch.__version__, torch.version.cuda, transformers.__version__, safetensors.__version__, tilelang.__version__)"
  uv pip freeze > /work/refvenv.freeze.txt
  ;;
sglenv)
  python3 -m venv /work/sglvenv
  /work/sglvenv/bin/pip install -q --upgrade pip
  /work/sglvenv/bin/pip install -q "sglang==0.5.23"
  /work/sglvenv/bin/pip freeze > /work/sglvenv.freeze.txt
  /work/sglvenv/bin/python -c "import sglang, deep_gemm, deep_ep, flash_mla, flashinfer, torch; print('sglenv ok', sglang.__version__, torch.__version__, flashinfer.__version__)"
  ;;
convert)
  . /work/refvenv/bin/activate
  cd /work/ref/inference
  mkdir -p /work/v4conv /work/logs
  for r in 0 1 2 3 4 5 6 7; do
    python /work/capture/convert_ranks.py --hf-ckpt-path /work/hf --save-path /work/v4conv --n-experts 384 \
      --model-parallel 8 --ranks $r > /work/logs/convert_r$r.log 2>&1 &
  done
  wait
  ls -la /work/v4conv; du -sh /work/v4conv
  ;;
esac
echo "DONE $1"
