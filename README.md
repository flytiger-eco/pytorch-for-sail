# PyTorch 2.14.1 CUDA-Compatible Build

Requirements: Linux x86_64, PPU driver, Docker; SDK 2.2.1 / CUDA 13.0 / Python 3.12.
Default dual-architecture build: `8.0a;8.9`.

Run the steps in order in Bash, using the same shell for each environment. Use a separate source directory from SAIL builds.

## 1. Prepare Sources (Host)

If you already have the deployment repository, enter it and skip the deployment `git clone` and `cd pytorch-cuda-compat` commands below.

```bash
set -euo pipefail

git clone --depth 1 --single-branch -b feature/v2.14.1-dev \
  https://github.com/flytiger-eco/pytorch-for-sail.git pytorch-cuda-compat
cd pytorch-cuda-compat
export COMPAT_ROOT="$PWD"

git clone --depth 1 --single-branch -b v2.14.1 \
  https://github.com/t-head/pytorch-for-sail.git pytorch
cd pytorch
git checkout --detach HEAD
git show -s --format='%H %s' HEAD

git apply --index "$COMPAT_ROOT"/patches/0001-*.patch
git submodule update --init third_party/cudafy-for-sail
test "$(git -C third_party/cudafy-for-sail rev-parse HEAD)" = \
  9d19a24573b8f0405fcd28770f7dee7d53901aac

git apply --index "$COMPAT_ROOT"/patches/000[234]-*.patch
git submodule sync --recursive
git submodule update --init --recursive --jobs 8
```

Resolve any command failure before continuing.

## 2. Start the Container (Host)

```bash
SDK_IMAGE=pkg.flytiger-eco.com/docker_release/ppu:sdk2.2.1-cuda13.0-ubuntu24-py312-20261103

DEVICE_ARGS=()
for device in /dev/alixpu*; do
  if [ -c "$device" ]; then DEVICE_ARGS+=(--device "$device"); fi
done

docker pull "$SDK_IMAGE"
docker run --name torch-cuda-compat-build -dit --entrypoint /bin/bash --shm-size=8g \
  "${DEVICE_ARGS[@]}" \
  -v "$COMPAT_ROOT:/workspace/pytorch-cuda-compat" \
  -w /workspace/pytorch-cuda-compat/pytorch "$SDK_IMAGE"
docker exec -it torch-cuda-compat-build bash
```

Run the remaining steps inside the container. Source directory: `/workspace/pytorch-cuda-compat/pytorch`.

## 3. Install Dependencies and Set Up the Environment (Container)

### 3.1 Install Build Dependencies

MKL dependency versions must match the image.

```bash
set -eo pipefail
export DEBIAN_FRONTEND=noninteractive PIP_BREAK_SYSTEM_PACKAGES=1
apt-get update
apt-get install -y --no-install-recommends \
  build-essential ca-certificates git ccache cmake ninja-build patch pkg-config \
  python3-dev libffi-dev libssl-dev libopenblas-dev libjpeg-dev libpng-dev \
  libgflags-dev libgoogle-glog-dev libprotobuf-dev protobuf-compiler libsndfile1-dev
python3 -m pip install 'numpy<2' 'scikit-build-core>=1.0' \
  'setuptools>=77.0.3,<82' 'sympy>=1.13.3' 'networkx>=2.5.1' \
  filelock jinja2 'fsspec>=0.8.5' pyyaml six requests pytest pytest-timeout

python3 -m pip install --ignore-installed \
  'packaging>=24.2' 'typing-extensions>=4.15,<5'
python3 -m pip install 'intel-openmp==2021.1.1' 'tbb==2021.1.1'
python3 -m pip check
```

### 3.2 Install the NCCL Compatibility Package

1. Download the PPU package matching the container from the [NCCL download page](https://www.flytiger-eco.com/download?businessType=NCCL): **Ubuntu 24.04 / x86_64 / SDK 2.2.1 / CUDA 13.0**.
2. Save it to `pytorch-cuda-compat/pkgs/` on the host and follow the package instructions in `/workspace/pytorch-cuda-compat/pkgs/` inside the container. Skip this if a matching version is already installed.
3. The commands below use `/usr/local/pccl`. For another installation path, adjust `source`, `NCCL_INCLUDE_DIR`, and `NCCL_LIB_DIR`.

### 3.3 Set Up the Build Environment

Run this block whenever you enter the container. Architecture settings:

| Target Device | `TORCH_CUDA_ARCH_LIST` |
|---|---|
| All three devices (default dual-architecture build) | `8.0a;8.9` |
| Zhenwu M890 | `8.9` |
| Zhenwu 810 | `8.0a` |
| Zhenwu 810E | `8.0a` |

```bash
set -eo pipefail
cd /workspace/pytorch-cuda-compat/pytorch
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
export BUILD_TEST=1 MAX_JOBS=128
export TORCH_CUDA_ARCH_LIST="8.0a;8.9"
export PYTORCH_BUILD_VERSION=2.14.1 PYTORCH_BUILD_NUMBER=0

unset TORCH_COMPAT_DERIVED_DIR
export TORCH_COMPAT_INPLACE=1
```

Use a new build directory when changing architectures; lower `MAX_JOBS` if memory is insufficient.

## 4. Build the Wheel (Container)

Save any existing wheels in `dist/` elsewhere before building.

```bash
python3 -m tools.cudafy_compat --inplace
python3 -m pip wheel . -v --no-build-isolation --no-deps --no-cache-dir \
  --wheel-dir dist 2>&1 | tee compile.log
```

Success output: `Successfully built torch`.
Wheel: `pytorch/dist/torch-2.14.1-cp312-cp312-linux_x86_64.whl`; log: `pytorch/compile.log`.

After conversion, do not run `tools.sailify` or update/reset submodules. If conversion fails or its inputs change, start from a fresh checkout; do not delete the conversion receipt or use `--force`. A build-only failure can be retried after fixing the environment.

## 5. Install and Verify (Container)

```bash
cd /workspace/pytorch-cuda-compat/pytorch
unset PYTHONPATH
python3 -m pip install --force-reinstall --no-deps \
  dist/torch-2.14.1-cp312-cp312-linux_x86_64.whl
python3 -m pip check

python3 -I - <<'PY'
import torch
print(torch.__version__, torch.version.cuda, torch.__file__)
assert torch.__version__ == "2.14.1"
assert torch.version.cuda == "13.0" and torch.cuda._is_compiled()
print("installed wheel import: OK")
PY
```

Check device usage first:

```bash
ppu-smi
```

Replace `CUDA_VISIBLE_DEVICES=0` with the physical index of an idle card.

```bash
CUDA_VISIBLE_DEVICES=0 timeout -k 10s 180s python3 -I - <<'PY'
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

assert torch.cuda.is_available()
a = torch.randn(64, 64, device="cuda")
assert torch.isfinite(a @ a.T).all()
q, k, v = [torch.randn(1, 8, 128, 64, device="cuda",
                      dtype=torch.bfloat16, requires_grad=True) for _ in range(3)]
with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
    out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
out.sum().backward()
torch.cuda.synchronize()
assert torch.isfinite(out).all()
assert all(x.grad is not None and torch.isfinite(x.grad).all() for x in (q, k, v))
print("matmul / Flash forward / backward: OK")
PY
```

The smoke test passes when it prints `matmul / Flash forward / backward: OK`.

## Re-enter the Container

```bash
docker exec -it torch-cuda-compat-build bash
```

If the container is stopped, run `docker start torch-cuda-compat-build` first. After entering it, run **3.3**.

## License

This repository uses the BSD 3-Clause License; see [LICENSE](LICENSE) and [NOTICE](NOTICE). Copyright for new compatibility code and modifications is held by Zhejiang Runhe Cloud Intelligence Technology Co., Ltd. Patches derived from public [PyTorch-for-SAIL](https://github.com/t-head/pytorch-for-sail) retain upstream copyright and license notices.
