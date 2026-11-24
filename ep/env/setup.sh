#!/bin/bash
# Build the EP study environment from scratch (no root, no GPU needed). Takes about 10 min.
# Result: venv ~/venvs/ep-power with torch 2.13.0+cu130, DeepGEMM, DeepEP, FlashInfer.
set -euo pipefail
source "$(dirname "$0")/env.sh"
DG_REV=5081f8513af57e61696de4f4f04b0e707ffb503e   # DeepGEMM 2.8.2
EP_REV=f6aa38fe06cd4a0489e7730365d4e0114970a2f3   # DeepEP 2.5.0

mkdir -p "$EP_DEPS/sysroot/debs"
# elfutils headers: DeepJIT includes <elfutils/libdwfl.h>; the node has the runtime libs only.
(cd "$EP_DEPS/sysroot/debs" && apt-get download libdw-dev libelf-dev)
(cd "$EP_DEPS/sysroot" && for d in debs/*.deb; do dpkg-deb -x "$d" .; done
 ln -sf /usr/lib/x86_64-linux-gnu/libdw.so.1 usr/lib/x86_64-linux-gnu/libdw.so
 ln -sf /usr/lib/x86_64-linux-gnu/libelf.so.1 usr/lib/x86_64-linux-gnu/libelf.so)

uv venv -q -p 3.12 "$EP_VENV"
uv pip install -q --index-url https://download.pytorch.org/whl/cu130 --extra-index-url https://pypi.org/simple \
  "torch==2.13.0" numpy ninja nvidia-ml-py packaging wheel setuptools "flashinfer-python==0.7.0.post1"
uv pip install -q "flashinfer-jit-cache==0.7.0.post1" --index-url https://flashinfer.ai/whl/cu130
# DeepEP needs NCCL >= 2.32.3 and the same libnccl as torch. torch pins 2.29.7; NCCL is
# backward compatible, so we override the pin (uv pip check reports this one conflict).
uv pip install -q --no-deps "nvidia-nccl-cu13==2.32.6"

for repo in DeepGEMM:$DG_REV DeepEP:$EP_REV; do
  name=${repo%%:*}; rev=${repo##*:}
  [ -d "$EP_DEPS/$name" ] || git clone -q https://github.com/deepseek-ai/$name "$EP_DEPS/$name"
  (cd "$EP_DEPS/$name" && git checkout -q "$rev" && git submodule update -q --init --recursive \
   && rm -rf build dist *.egg-info && python setup.py bdist_wheel > "$EP_DEPS/${name}_build.log" 2>&1)
  uv pip install -q --no-deps "$EP_DEPS/$name"/dist/*.whl
done
python -c "import deep_gemm, deep_ep, flashinfer; print('ok')"
