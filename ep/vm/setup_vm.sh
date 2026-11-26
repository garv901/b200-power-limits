#!/bin/bash
# Lor 4x B200 VM (nvidia/cuda:13.1.0-devel-ubuntu24.04, root): same versions as ep/env/setup.sh.
set -euxo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update -q && apt-get install -yq git curl python3 python3-dev libdw-dev libelf-dev pciutils > /dev/null
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH=$HOME/.local/bin:$PATH
export EP_DEPS=/work/deps EP_VENV=/work/venv CUDA_HOME=/usr/local/cuda
mkdir -p $EP_DEPS
uv venv -q -p 3.12 $EP_VENV
. $EP_VENV/bin/activate
uv pip install -q --index-url https://download.pytorch.org/whl/cu130 --extra-index-url https://pypi.org/simple \
  "torch==2.13.0" numpy ninja nvidia-ml-py packaging wheel setuptools "flashinfer-python==0.7.0.post1" huggingface_hub
uv pip install -q "flashinfer-jit-cache==0.7.0.post1" --index-url https://flashinfer.ai/whl/cu130
uv pip install -q --no-deps "nvidia-nccl-cu13==2.32.6"
for repo in DeepGEMM:5081f8513af57e61696de4f4f04b0e707ffb503e DeepEP:f6aa38fe06cd4a0489e7730365d4e0114970a2f3; do
  name=${repo%%:*}; rev=${repo##*:}
  [ -d "$EP_DEPS/$name" ] || git clone -q https://github.com/deepseek-ai/$name "$EP_DEPS/$name"
  (cd "$EP_DEPS/$name" && git checkout -q "$rev" && git submodule update -q --init --recursive \
   && rm -rf build dist *.egg-info && MAX_JOBS=32 python setup.py bdist_wheel > "$EP_DEPS/${name}_build.log" 2>&1)
  uv pip install -q --no-deps "$EP_DEPS/$name"/dist/*.whl
done
python -c "import torch, deep_gemm, deep_ep, flashinfer; print('ok', torch.__version__, torch.cuda.device_count())"
