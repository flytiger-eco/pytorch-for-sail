# PyTorch 2.14.1 CUDA-Compatible Build

Requirements: Linux x86_64, PPU driver, Docker; SDK 2.2.1 / CUDA 13.0 / Python 3.12.
Default architectures: `8.0a;8.9`. For `torch-2.14.1-sm80a-dh`, use `8.0a`.

Run the commands in Bash (`bash` on a tcsh host). Use a CUDA-compat checkout separate from SAIL builds. This guide uses SDK 2.2.1, not the SDK 2.2.2 Dockerfiles.

## 1. Prepare Sources (Host)

For fresh sources only. If the deployment repository exists, skip cloning. If compatibility patches are already applied, skip this section.

```bash
set -euo pipefail

git clone --single-branch -b v2.14.1 \
  https://github.com/flytiger-eco/pytorch-for-sail.git pytorch-cuda-compat
cd pytorch-cuda-compat
export COMPAT_ROOT="$PWD"

# Use the exact source commit recorded by this deployment checkout.
PIN="$(git rev-parse HEAD:pytorch)"
git submodule update --init -- pytorch
test "$(git -C pytorch rev-parse HEAD)" = "$PIN"
git -C pytorch show -s --format='%H %s' HEAD

git -C pytorch apply --check --index "$COMPAT_ROOT"/patches/*.patch
git -C pytorch apply --index "$COMPAT_ROOT"/patches/*.patch
git -C pytorch submodule update --init --recursive
git -C pytorch submodule status --recursive
```

Submodule status must start with a space. `-` means uninitialized, `+` a different commit, and `U` a conflict. Resolve these before building. Keep existing changes; do not use `--remote` or reapply patches.

## 2. Start the Container (Host)

Use the existing container:

```bash
export CONTAINER_NAME=torch-2.14.1-sm80a-dh
docker inspect "$CONTAINER_NAME" --format '{{.State.Status}} {{json .Mounts}}'
docker exec -it "$CONTAINER_NAME" bash
```

If stopped, run `docker start "$CONTAINER_NAME"` first. Inside the container, set:

```bash
export COMPAT_ROOT=/workspace/pytorch-cuda-compat
export PYTORCH_DIR=/opt/pytorch-readme-21cd524-20261219
export TORCH_CUDA_ARCH_LIST="8.0a"
```

This local checkout uses `21cd524` plus four compatibility patches. The mounted sources and old wheel are unchanged.

For a new container, choose an unused name and run on the host:

```bash
SDK_IMAGE=pkg.flytiger-eco.com/docker_release/ppu:sdk2.2.1-cuda13.0-ubuntu24-py312-20261103
CONTAINER_NAME="${CONTAINER_NAME:-torch-cuda-compat-build}"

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

Run the remaining steps inside the container. Set `COMPAT_ROOT` to the mounted deployment directory. Mount the parent repository so submodule Git metadata stays accessible.

For Git ownership errors, trust only the reported path, e.g. `git -c safe.directory="$COMPAT_ROOT/pytorch" status`. NAS builds can be slow; use a local checkout if needed.

## 3. Build Environment (Container)

### 3.1 Dependencies

Skip installation if the required versions are installed and `pip check` passes. Otherwise use public PyPI; the image's index may lack `scikit-build-core>=1.0`.

```bash
set -eo pipefail
export DEBIAN_FRONTEND=noninteractive PIP_BREAK_SYSTEM_PACKAGES=1
export PIP_INDEX_URL=https://pypi.org/simple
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

### 3.2 NCCL

The image includes `/usr/local/pccl/nccl_wrapper`; no separate download is needed.

If missing, get the Ubuntu 24.04 / x86_64 / SDK 2.2.1 / CUDA 13.0 package from the [NCCL download page](https://www.flytiger-eco.com/download?businessType=NCCL). Adjust the paths if installed elsewhere.

### 3.3 Environment Variables

Run after each container login. Choose the target architecture:

| Target Device | `TORCH_CUDA_ARCH_LIST` |
|---|---|
| Dual architecture (default) | `8.0a;8.9` |
| Zhenwu M890 / M890P | `8.9` |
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
export BUILD_TEST=1 MAX_JOBS=128
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.0a;8.9}"
export TORCH_BUILD_DIR="${TORCH_BUILD_DIR:-build}"
export PYTORCH_BUILD_VERSION=2.14.1 PYTORCH_BUILD_NUMBER=0

unset TORCH_COMPAT_DERIVED_DIR PYTORCH_SAIL_ARCH PYTHONPATH
export TORCH_COMPAT_INPLACE=1

# Reuse six instead of downloading it during the NNPACK build.
SIX_SOURCE_DIR="$(python3 -I -c 'from pathlib import Path; import six; print(Path(six.__file__).parent)')"
test -f "$SIX_SOURCE_DIR/six.py"
export CMAKE_ARGS="${CMAKE_ARGS:+$CMAKE_ARGS }-DPYTHON_SIX_SOURCE_DIR=$SIX_SOURCE_DIR"
```

Use `8.0a` for this container, not `8.0` or `sm80a`. Lower `MAX_JOBS` if resources are limited. `BUILD_TEST=1` builds tests; it does not run them.

## 4. Compile and Install (Container)

Editable installation compiles Torch but does not save a wheel in `dist/`. Keep existing artifacts. Reuse a cache only for the same architecture; otherwise select a new `TORCH_BUILD_DIR`.

```bash
python3 -I - <<'PY'
import os
from pathlib import Path
cache = Path(os.environ['TORCH_BUILD_DIR']) / 'CMakeCache.txt'
if cache.exists():
    entries = [line.split('=', 1)[1] for line in cache.read_text().splitlines()
               if line.startswith('TORCH_CUDA_ARCH_LIST:')]
    expected = set(os.environ['TORCH_CUDA_ARCH_LIST'].split(';'))
    assert entries and set(entries[0].split(';')) == expected, 'Build cache architecture mismatch'
PY
BUILD_LOG="compile-$(date +%Y%m%d-%H%M%S).log"
python3 -m pip install -e . -v --no-build-isolation --no-deps \
  -C "build-dir=$TORCH_BUILD_DIR" 2>&1 | tee "$BUILD_LOG"
```

CMake converts third-party sources automatically. Success: zero exit status and `Successfully installed torch-2.14.1`.

If conversion fails or its inputs change, use a fresh checkout. Do not run `tools.sailify`, update/reset converted submodules, or delete the conversion receipt. Environment-only failures may be retried.

## 5. Verify (Container)

```bash
cd "$PYTORCH_DIR"
unset PYTHONPATH
python3 -m pip check

python3 -I - <<'PY'
import os
import torch
print(torch.__version__, torch.version.cuda, torch.__file__)
assert torch.__version__ == "2.14.1"
assert torch.version.cuda == "13.0" and torch.cuda._is_compiled()
expected = {'sm_' + arch.replace('.', '') for arch in os.environ['TORCH_CUDA_ARCH_LIST'].split(';')}
actual = set(torch.cuda.get_arch_list())
print('Compiled architectures:', sorted(actual))
assert actual == expected, (actual, expected)
a = torch.arange(16, dtype=torch.float32).reshape(4, 4).requires_grad_()
(a @ a.T).sum().backward()
assert torch.isfinite(a.grad).all()
print("import / arch / CPU forward and backward: OK")
PY
```

Check device usage first:

```bash
ppu-smi
```

Choose an available card with `CUDA_VISIBLE_DEVICES`: 810 / 810E for `8.0a`, M890 / M890P for `8.9`. Without matching hardware, GPU checks remain incomplete.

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

Selected C++ tests (`BUILD_TEST=1`):

```bash
"$TORCH_BUILD_DIR/bin/c10_Scalar_test"
"$TORCH_BUILD_DIR/bin/c10_SizesAndStrides_test"
"$TORCH_BUILD_DIR/bin/c10_CompileTimeFunctionPointer_test"
```

Validated: Torch 2.14.1 / CUDA 13.0 / `sm_80a`, CPU forward/backward, PPU matmul, Flash forward/backward, and 23 C++ tests passed. Full UT and `sm_89` hardware were not tested.

## License

This repository uses the BSD 3-Clause License; see [LICENSE](LICENSE) and [NOTICE](NOTICE). Copyright for new compatibility code and modifications is held by Zhejiang Runhe Cloud Intelligence Technology Co., Ltd. Patches derived from public [PyTorch-for-SAIL](https://github.com/t-head/pytorch-for-sail) retain upstream copyright and license notices.
