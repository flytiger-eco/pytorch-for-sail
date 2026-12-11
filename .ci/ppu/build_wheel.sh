#!/usr/bin/env bash
set -euo pipefail

DEPLOY_ROOT="$(cd "${REPO_DIR:?REPO_DIR is not set}" && pwd)"
export COMPAT_ROOT="$DEPLOY_ROOT"
CI_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_ENVIRONMENT="${BUILD_ENVIRONMENT:-}"
TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.0a;8.9}"
MAX_JOBS="${MAX_JOBS:-128}"
SDK_INSTALL_DIR="${SDK_INSTALL_DIR:-/usr/local}"
NCCL_URL="${NCCL_URL:-https://pkg.flytiger-eco.com/artifactory/generic-local/NCCL/v2.2.3/nccl-2.27.3-v13_ubuntu2404_sdk-v2.2.3.tar.gz}"
UPSTREAM_URL="https://github.com/t-head/pytorch-for-sail.git"
UPSTREAM_BRANCH=v2.14.1
CUDAFY_COMMIT=9d19a24573b8f0405fcd28770f7dee7d53901aac
export DEBIAN_FRONTEND=noninteractive PIP_BREAK_SYSTEM_PACKAGES=1

REPO_DIR="$DEPLOY_ROOT/pytorch"
export REPO_DIR
git clone --depth 1 --single-branch -b "$UPSTREAM_BRANCH" "$UPSTREAM_URL" "$REPO_DIR"
git -C "$REPO_DIR" checkout --detach HEAD
cd "$REPO_DIR"
git show -s --format='%H %s' HEAD
UPSTREAM_COMMIT=$(git rev-parse HEAD)

shopt -s nullglob
FIRST_PATCHES=("$COMPAT_ROOT"/patches/0001-*.patch)
COMPAT_PATCHES=("$COMPAT_ROOT"/patches/000[234]-*.patch)
if [[ ${#FIRST_PATCHES[@]} -ne 1 || ${#COMPAT_PATCHES[@]} -ne 3 ]]; then
    echo "[build_wheel] Expected one 0001 patch and three 0002/0003/0004 patches" >&2
    exit 1
fi
git apply --check --index "${FIRST_PATCHES[@]}"
git apply --index "${FIRST_PATCHES[@]}"
git submodule update --init third_party/cudafy-for-sail
ACTUAL_CUDAFY_COMMIT=$(git -C third_party/cudafy-for-sail rev-parse HEAD)
if [[ "$ACTUAL_CUDAFY_COMMIT" != "$CUDAFY_COMMIT" ]]; then
    echo "[build_wheel] cudafy revision mismatch: expected $CUDAFY_COMMIT, got $ACTUAL_CUDAFY_COMMIT" >&2
    exit 1
fi
git apply --check --index "${COMPAT_PATCHES[@]}"
git apply --index "${COMPAT_PATCHES[@]}"
git submodule sync --recursive
git submodule update --init --recursive --jobs 8

DEPLOY_COMMIT=$(cat /tmp/ppu_source_commit 2>/dev/null || git -C "$DEPLOY_ROOT" rev-parse --short HEAD)
COMMIT="${DEPLOY_COMMIT}_${UPSTREAM_COMMIT}"
ARTIFACT_DIR="$DEPLOY_ROOT/dist"
WHL_STAMP="$ARTIFACT_DIR/.built_${COMMIT}_${TORCH_CUDA_ARCH_LIST// /_}"
mkdir -p "$ARTIFACT_DIR"
if [[ -f "$WHL_STAMP" && "${FORCE_REBUILD:-0}" != "1" ]]; then
    echo "[build_wheel] Existing build found: $WHL_STAMP"
    test -f "$ARTIFACT_DIR/ppu-test-source.tar.gz"
    test -f "$ARTIFACT_DIR/ppu-test-source.sha256"
    test -f "$ARTIFACT_DIR/ppu-source-commit"
    test -f "$ARTIFACT_DIR/compile.log"
    ls "$ARTIFACT_DIR"/torch-*.whl
    exit 0
fi

echo "[build_wheel] deployment=$DEPLOY_COMMIT upstream=$UPSTREAM_COMMIT"
echo "[build_wheel] BUILD_ENVIRONMENT=$BUILD_ENVIRONMENT arch=$TORCH_CUDA_ARCH_LIST"

tar --exclude='./.git' --exclude='./third_party' --exclude='./build' --exclude='./dist' \
    --exclude='./compile.log' -czf "$ARTIFACT_DIR/ppu-test-source.tar.gz" .
printf '%s\n' "$UPSTREAM_COMMIT" > "$ARTIFACT_DIR/ppu-source-commit"
(cd "$ARTIFACT_DIR" && sha256sum ppu-test-source.tar.gz > ppu-test-source.sha256)

apt-get update
apt-get install -y --no-install-recommends \
    build-essential ca-certificates git ccache cmake ninja-build patch pkg-config wget \
    python3-dev libffi-dev libssl-dev libopenblas-dev libjpeg-dev libpng-dev \
    libgflags-dev libgoogle-glog-dev libprotobuf-dev protobuf-compiler libsndfile1-dev
python3 -m pip install \
    'scikit-build-core>=1.0' 'setuptools>=77.0.3,<82' \
    'sympy>=1.13.3' 'networkx>=2.5.1' filelock jinja2 'fsspec>=0.8.5' \
    pyyaml six requests pytest pytest-timeout
python3 -m pip install numpy==2.1.0
python3 -m pip list | grep numpy
# apt-installed packages lack RECORD metadata; overwrite them without attempting an uninstall.
python3 -m pip install --ignore-installed 'packaging>=24.2' 'typing-extensions>=4.15,<5'
python3 -m pip install 'intel-openmp==2021.1.1' 'tbb==2021.1.1'
python3 -m pip check
echo "[build_wheel] cmake=$(cmake --version | head -1)"

# Install the requested NCCL package even if the image includes PCCL; never silently reuse an older version.
NCCL_TARBALL=$(mktemp "${TMPDIR:-/tmp}/ppu-nccl.XXXXXX")
wget -nv --tries=3 -O "$NCCL_TARBALL" "$NCCL_URL"
tar -xf "$NCCL_TARBALL" -C "$SDK_INSTALL_DIR"
cat "$SDK_INSTALL_DIR/pccl/release.yaml"
source "$CI_DIR/sdk_env.sh"
set +u
source "$SDK_INSTALL_DIR/pccl/envsetup.sh"
set -u
export CUDA_HOME="$SDK_INSTALL_DIR/PPU_SDK/CUDA_SDK"
export CUDA_PATH="$CUDA_HOME" CUDA_TOOLKIT_ROOT_DIR="$CUDA_HOME"
export CUDACXX="$CUDA_HOME/bin/nvcc"
export PATH="$CUDA_HOME/bin:$PATH"
export NCCL_HOME="$SDK_INSTALL_DIR/pccl/nccl_wrapper"
export NCCL_INCLUDE_DIR="$NCCL_HOME/include" NCCL_LIB_DIR="$NCCL_HOME/lib"
export LD_LIBRARY_PATH="$NCCL_LIB_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
test -x "$CUDACXX"
test -f "$NCCL_INCLUDE_DIR/nccl.h"
test -e "$NCCL_LIB_DIR/libnccl.so"
source "$CI_DIR/ccache_env.sh"

if [[ "$MAX_JOBS" == "0" ]]; then
    MAX_JOBS=$(nproc)
    MAX_JOBS=$((MAX_JOBS > 2 ? MAX_JOBS - 2 : 1))
fi
MEM_GB=$(awk '/^MemTotal:/ {printf "%d", $2 / 1024 / 1024}' /proc/meminfo 2>/dev/null || echo 0)
MEM_PER_JOB_GB="${PPU_MEM_PER_JOB_GB:-4}"
if [[ "${MEM_GB:-0}" -gt 0 ]]; then
    MEM_CAP=$((MEM_GB / MEM_PER_JOB_GB))
    if [[ "$MEM_CAP" -lt 1 ]]; then
        MEM_CAP=1
    fi
    if [[ "$MAX_JOBS" -gt "$MEM_CAP" ]]; then
        echo "[build_wheel] Lowering MAX_JOBS=$MAX_JOBS to memory cap $MEM_CAP"
        MAX_JOBS="$MEM_CAP"
    fi
fi
export MAX_JOBS
PPU_LINK_JOBS="${PPU_LINK_JOBS:-2}"
export CMAKE_JOB_POOLS="link=${PPU_LINK_JOBS}"
export CMAKE_JOB_POOL_LINK=link
export PYTORCH_VERSION=2.14.1 PYTORCH_BUILD_VERSION=2.14.1 PYTORCH_BUILD_NUMBER=0
export USE_SAIL=0 USE_PPU=1 USE_CUDA=1 USE_PCCL=0
export USE_NCCL=1 USE_DISTRIBUTED=1 USE_SYSTEM_NCCL=1
export USE_FLASH_ATTENTION="${USE_FLASH_ATTENTION:-1}"
export USE_FLEX_FLASH_ATTENTION="${USE_FLEX_FLASH_ATTENTION:-0}"
export USE_ELEMENTWISE_OPT="${USE_ELEMENTWISE_OPT:-0}"
export BUILD_CAFFE2=False BUILD_TEST=1
export TORCH_CUDA_ARCH_LIST TORCH_COMPAT_INPLACE=1
export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"
unset TORCH_COMPAT_DERIVED_DIR

# Optional ROCm submodules are unused by PPU builds, but upstream CMake checks their directories.
for optional_submodule in aiter composable_kernel; do
    mkdir -p "third_party/$optional_submodule"
    if [[ ! -f "third_party/$optional_submodule/CMakeLists.txt" ]]; then
        printf 'cmake_minimum_required(VERSION 3.27)\nproject(optional_rocm_stub NONE)\n' \
            > "third_party/$optional_submodule/CMakeLists.txt"
    fi
done

BUILD_START=$(date +%s)
# pipefail preserves cudafy/pip failures instead of hiding their exit codes behind tee.
python3 -m tools.cudafy_compat --inplace 2>&1 | tee "$ARTIFACT_DIR/compile.log"
python3 -m pip wheel . -v --no-build-isolation --no-deps --no-cache-dir \
    --wheel-dir dist 2>&1 | tee -a "$ARTIFACT_DIR/compile.log"
BUILD_DURATION=$(($(date +%s) - BUILD_START))
echo "$BUILD_DURATION" > /tmp/ppu_build_duration_sec
shopt -s nullglob
WHLS=("$REPO_DIR"/dist/torch-*.whl)
if [[ ${#WHLS[@]} -ne 1 ]]; then
    echo "[build_wheel] Expected exactly one torch wheel, found ${#WHLS[@]}" >&2
    exit 1
fi
cp "${WHLS[0]}" "$ARTIFACT_DIR/"
if [[ "${PPU_CCACHE_ENABLED:-0}" == "1" ]]; then
    ccache -s 2>/dev/null | sed 's/^/[build_wheel] ccache /' || true
fi
basename "${WHLS[0]}" > "$WHL_STAMP"
ls "$ARTIFACT_DIR"/
echo "[build_wheel] Done in ${BUILD_DURATION}s: ${WHLS[0]}"
