# PyTorch 2.15.0 CUDA-Compatible Build

PyTorch built against CUDA-compatible PPU headers instead of a SAIL runtime: pinned sources plus compatibility patches and the PPU NCCL wrapper, compiled in a PPU SDK container. The build reports CUDA 13.0 and runs through the standard `torch.cuda` API.

Run the commands in Bash; each fenced block is a Bash script. If your login shell is csh/tcsh, type `bash` first.

Requirements: Linux x86_64, PPU driver, Docker, Python 3.12; the SDK 2.2.2 image ships CUDA 13.0.

## 1. Prepare Sources (Host)

For a fresh checkout only; skip if the repository and patches are already in place.

```bash
set -euo pipefail

git clone --single-branch -b v2.15.0 \
  https://github.com/flytiger-eco/pytorch-for-sail.git pytorch-cuda-compat
cd pytorch-cuda-compat
export COMPAT_ROOT="$PWD"

# Check out the revision pinned for the pytorch submodule.
git submodule update --init -- pytorch
test "$(git -C pytorch rev-parse HEAD)" = "$(git rev-parse HEAD:pytorch)"
git -C pytorch show -s --format='%H %s' HEAD

# Apply the CUDA-compat patches to the pinned sources.
git -C pytorch apply --check --index "$COMPAT_ROOT"/patches/*.patch
git -C pytorch apply --index "$COMPAT_ROOT"/patches/*.patch
# Fetch the pinned third-party submodules.
git -C pytorch submodule update --init --recursive
git -C pytorch submodule status --recursive
```

`git submodule status` must start with a space; `-` is uninitialized, `+` a different commit, `U` a conflict. Fix these before building. Keep local changes; do not use `--remote` or reapply patches.

## 2. Start the Container (Host)

Reuse an existing container (replace the name):

```bash
export CONTAINER_NAME=your-container-name
docker inspect "$CONTAINER_NAME" --format '{{.State.Status}} {{json .Mounts}}'
docker exec -it "$CONTAINER_NAME" bash
```

If stopped, run `docker start "$CONTAINER_NAME"` first.

Or create one on the host with an unused name:

```bash
SDK_IMAGE=pkg.flytiger-eco.com/docker_release/ppu:sdk2.2.2-cuda13.0-ubuntu24-py312-20261210
CONTAINER_NAME=${CONTAINER_NAME:-torch-cuda-compat-build}

DEVICE_ARGS=()
for device in /dev/alixpu* /dev/alixpu-caps/* /dev/alixpu-caps-imex-channels/*; do
  if [ -c "$device" ]; then DEVICE_ARGS+=(--device "$device"); fi
done

docker pull "$SDK_IMAGE"
docker run --name "$CONTAINER_NAME" -dit --entrypoint /bin/bash --shm-size=8g \
  "${DEVICE_ARGS[@]}" \
  -v "$COMPAT_ROOT:$COMPAT_ROOT" -e "COMPAT_ROOT=$COMPAT_ROOT" \
  -w "$COMPAT_ROOT/pytorch" "$SDK_IMAGE"
docker exec -it "$CONTAINER_NAME" bash
```

Run the remaining steps inside the container. A reused container needs `export COMPAT_ROOT="$PWD"` at the repository root (creation sets it automatically); a separate source checkout needs `PYTORCH_DIR` instead. Mount sources with the repository so submodule Git metadata stays accessible.

For Git ownership errors, trust only the reported path, e.g. `git -c safe.directory="$COMPAT_ROOT/pytorch" status`. Use local storage if the mounted filesystem is too slow.

## 3. Build Environment (Container)

### 3.1 Dependencies

Dependencies match the fork's official wheel build: `requirements.txt` plus the `numpy` and `cmake` pins from `.ci/ppu/build_wheel.sh`. Skip if satisfied and `pip check` passes; otherwise install from public PyPI (the image's index lacks `scikit-build-core>=1.0`).

```bash
set -eo pipefail
export DEBIAN_FRONTEND=noninteractive PIP_BREAK_SYSTEM_PACKAGES=1
export PIP_INDEX_URL=https://pypi.org/simple
apt-get update
apt-get install -y --no-install-recommends \
  build-essential ca-certificates git ccache cmake ninja-build patch pkg-config \
  python3-dev libffi-dev libssl-dev libopenblas-dev libjpeg-dev libpng-dev \
  libgflags-dev libgoogle-glog-dev libprotobuf-dev protobuf-compiler libsndfile1-dev
python3 -m pip install -r "$COMPAT_ROOT/pytorch/requirements.txt" \
  'numpy==2.1.0' 'cmake==3.31.10' pytest pytest-timeout
python3 -m pip install 'intel-openmp==2021.1.1' 'tbb==2021.1.1'
python3 -m pip check
```

### 3.2 NCCL

The SDK 2.2.2 image ships `/usr/local/pccl` with the NCCL 2.27.3 wrapper. The 2.15.0 build is validated with NCCL 2.30.4, so replace the bundled copy in every new container. Take the Ubuntu 24.04 / x86_64 / SDK 2.2.2 / CUDA 13.0 package from the [NCCL download page](https://www.flytiger-eco.com/download?businessType=NCCL), or use the direct link below and verify its checksum:

```bash
set -eo pipefail
export NCCL_PACKAGE_URL="${NCCL_PACKAGE_URL:-https://pkg.flytiger-eco.com/artifactory/generic-local/NCCL/v2.3.0/nccl-2.30.4-v13_ubuntu2404_sdk-v2.3.0.tar.gz}"
export NCCL_PACKAGE_SHA256="${NCCL_PACKAGE_SHA256:-7a19f31f627dc4633c87ac9364f07def105bcbdf82ed9af867a5e505c5bcb384}"
NCCL_TARBALL="/tmp/$(basename "$NCCL_PACKAGE_URL")"
curl -fL --retry 3 --retry-delay 2 -o "$NCCL_TARBALL" "$NCCL_PACKAGE_URL"
echo "$NCCL_PACKAGE_SHA256  $NCCL_TARBALL" | sha256sum -c -
tar -zxf "$NCCL_TARBALL" -C /usr/local
rm -f "$NCCL_TARBALL"
```

Extraction into `/usr/local` updates `/usr/local/pccl` to 2.3.0 and points the wrapper at `libnccl.so.2.30.4`; after the build, `torch.cuda.nccl.version()` reports `(2, 30, 4)`.

### 3.3 Environment Variables

Run after every container login. Pick `TORCH_CUDA_ARCH_LIST` per the table:

| Target Device | `TORCH_CUDA_ARCH_LIST` |
|---|---|
| All supported devices | `8.0a;8.9` |
| Zhenwu M890 | `8.9` |
| Zhenwu 810 / 810E | `8.0a` |

```bash
set -eo pipefail
export PYTORCH_DIR="${PYTORCH_DIR:-$COMPAT_ROOT/pytorch}"
cd "$PYTORCH_DIR"
export PIP_BREAK_SYSTEM_PACKAGES=1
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

# Reuse six instead of downloading it during the NNPACK build.
SIX_SOURCE_DIR="$(python3 -I -c 'from pathlib import Path; import six; print(Path(six.__file__).parent)')"
test -f "$SIX_SOURCE_DIR/six.py"
export CMAKE_ARGS="${CMAKE_ARGS:+$CMAKE_ARGS }-DPYTHON_SIX_SOURCE_DIR=$SIX_SOURCE_DIR"
```

These are the example defaults; export your own `TORCH_CUDA_ARCH_LIST` (table above), `MAX_JOBS`, or build paths first.

## 4. Compile and Install (Container)

### 4.1 Compile and Install

Editable install: compiles Torch, saves no distributable wheel in `dist/`. Reuse the cache only for the same architecture; otherwise pick a new `TORCH_BUILD_DIR`.

```bash
set -eo pipefail
cd "$PYTORCH_DIR"
BUILD_LOG="compile-$(date +%Y%m%d-%H%M%S).log"
python3 -m pip install -e . -v --no-build-isolation --no-deps \
  -C "build-dir=$TORCH_BUILD_DIR" 2>&1 | tee "$BUILD_LOG"
```

Success: zero exit status and `Successfully installed torch-2.15.0`.

### 4.2 Build a Distributable Wheel (Optional)

When a wheel is needed, run this in the same configured container environment. This is a non-editable build and does not install the wheel. Compatible build caches may be reused, but additional compilation can occur.

```bash
set -eo pipefail
cd "$PYTORCH_DIR"
python3 -m pip wheel . -v --no-build-isolation --no-deps \
  -C "build-dir=$TORCH_BUILD_DIR" --wheel-dir dist
```

Success: zero exit status and `Successfully built torch`. The wheel is saved to `$PYTORCH_DIR/dist/torch-*.whl`, normally `$COMPAT_ROOT/pytorch/dist/`. Preserve existing wheels before rebuilding: a same-name wheel may be overwritten. With the bind mount in Section 2, the wheel is also available at the same host path; copy it out if using container-local storage.

### 4.3 Verify the Installation

Verify the installation from Section 4.1 independently outside the source tree:

```bash
set -eo pipefail
python3 -m pip check
cd /tmp
unset PYTHONPATH
python3 -c "import torch; print(torch.__version__); assert torch.__version__ == '2.15.0'; assert torch.cuda._is_compiled(), 'torch was not built with CUDA support'"
```

If the automatic source conversion fails or its inputs change, start from a fresh checkout. Do not run `tools.sailify`, update/reset converted submodules, or delete the conversion receipt. Only environment-related failures are safe to retry.

## License

This repository uses the BSD 3-Clause License; see [LICENSE](LICENSE) and [NOTICE](NOTICE). Copyright for new compatibility code and modifications is held by Zhejiang Runhe Cloud Intelligence Technology Co., Ltd. Patches derived from public [PyTorch-for-SAIL](https://github.com/t-head/pytorch-for-sail) retain upstream copyright and license notices.
