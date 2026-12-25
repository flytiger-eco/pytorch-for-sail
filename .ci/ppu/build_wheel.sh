#!/usr/bin/env bash
set -eo pipefail

export COMPAT_ROOT="$(cd "${REPO_DIR:?REPO_DIR is not set}" && pwd)"
cd "$COMPAT_ROOT"
git submodule update --init -- pytorch
test "$(git -C pytorch rev-parse HEAD)" = "$(git rev-parse HEAD:pytorch)"
git -C pytorch show -s --format='%H %s' HEAD
git -C pytorch apply --check --index "$COMPAT_ROOT"/patches/*.patch
git -C pytorch apply --index "$COMPAT_ROOT"/patches/*.patch
git -C pytorch submodule update --init --recursive
git -C pytorch submodule status --recursive

export DEBIAN_FRONTEND=noninteractive PIP_BREAK_SYSTEM_PACKAGES=1
export PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
apt-get update
apt-get install -y --no-install-recommends \
  build-essential ca-certificates curl git ccache cmake ninja-build patch pkg-config \
  python3-dev libffi-dev libssl-dev libopenblas-dev libjpeg-dev libpng-dev \
  libgflags-dev libgoogle-glog-dev libprotobuf-dev protobuf-compiler libsndfile1-dev
python3 -m pip install -r "$COMPAT_ROOT/pytorch/requirements.txt" \
  'numpy==2.1.0' 'cmake==3.31.10' pytest==7.3.2
python3 -m pip install 'intel-openmp==2021.1.1' 'tbb==2021.1.1'

python3 -m pip check

export PYTORCH_DIR="${PYTORCH_DIR:-$COMPAT_ROOT/pytorch}"
cd "$PYTORCH_DIR"
export PIP_BREAK_SYSTEM_PACKAGES=1

export NCCL_URL="${NCCL_URL:-https://pkg.flytiger-eco.com/artifactory/generic-local/NCCL/v2.3.0/nccl-2.30.4-v13_ubuntu2404_sdk-v2.3.0.tar.gz}"
NCCL_TARBALL="/tmp/$(basename "$NCCL_URL")"
echo "[build_wheel] Downloading NCCL: $NCCL_URL"
curl -fSL --retry 3 -o "$NCCL_TARBALL" "$NCCL_URL"
echo "[build_wheel] Extracting NCCL to /usr/local/"
tar -zxf "$NCCL_TARBALL" -C /usr/local/
test -f /usr/local/pccl/envsetup.sh

source /usr/local/PPU_SDK/envsetup.sh
source /usr/local/pccl/envsetup.sh
export CUDA_HOME=/usr/local/PPU_SDK/CUDA_SDK
export CUDA_PATH="$CUDA_HOME" CUDA_TOOLKIT_ROOT_DIR="$CUDA_HOME"
export CUDACXX="$CUDA_HOME/bin/nvcc" PATH="$CUDA_HOME/bin:$PATH"

export NCCL_INCLUDE_DIR=/usr/local/pccl/nccl_wrapper/include
export NCCL_LIB_DIR=/usr/local/pccl/nccl_wrapper/lib
export LD_LIBRARY_PATH="$NCCL_LIB_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
test -f "$NCCL_INCLUDE_DIR/nccl.h"
test -e "$NCCL_LIB_DIR/libnccl.so"

export USE_PPU=1 USE_CUDA=1 USE_SAIL=0
export USE_PCCL=0 USE_NCCL=1 USE_SYSTEM_NCCL=1
export USE_FLASH_ATTENTION=1 USE_FLEX_FLASH_ATTENTION=0 USE_ELEMENTWISE_OPT=0
export BUILD_TEST=1 MAX_JOBS="${MAX_JOBS:-128}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.0a;8.9}"
export TORCH_BUILD_DIR="${TORCH_BUILD_DIR:-build}"
export PYTORCH_BUILD_VERSION=2.15.0 PYTORCH_BUILD_NUMBER=0

unset TORCH_COMPAT_DERIVED_DIR PYTORCH_SAIL_ARCH PYTHONPATH
export TORCH_COMPAT_INPLACE=1

SIX_SOURCE_DIR="$(python3 -I -c 'from pathlib import Path; import six; print(Path(six.__file__).parent)')"
test -f "$SIX_SOURCE_DIR/six.py"
export CMAKE_ARGS="${CMAKE_ARGS:+$CMAKE_ARGS }-DPYTHON_SIX_SOURCE_DIR=$SIX_SOURCE_DIR"

cd "$PYTORCH_DIR"
python3 -m pip wheel . -v --no-build-isolation --no-deps \
  -C "build-dir=$TORCH_BUILD_DIR" --wheel-dir "$COMPAT_ROOT/dist"