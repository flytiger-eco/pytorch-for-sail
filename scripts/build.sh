#!/usr/bin/env bash
# build.sh - build and smoke-test the CUDA-compat wheel in a build container.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"

# Build in the original pytorch/ checkout by default; do not copy sources or select another build directory.
PYTORCH_DIR="${PYTORCH_DIR:-$REPO_ROOT/pytorch}"
if [ ! -f "$PYTORCH_DIR/pyproject.toml" ]; then
    echo "ERROR: source tree not found: $PYTORCH_DIR; run scripts/setup.sh first." >&2
    exit 1
fi
PYTORCH_DIR="$(cd "$PYTORCH_DIR" && pwd)"
CONTAINER_PYTORCH_DIR="${CONTAINER_PYTORCH_DIR:-$PYTORCH_DIR}"
CONTAINER_NAME="${CONTAINER_NAME:-}"
DOCKER_IMAGE="${DOCKER_IMAGE:-}"
if { [ -z "$CONTAINER_NAME" ] && [ -z "$DOCKER_IMAGE" ]; } || \
   { [ -n "$CONTAINER_NAME" ] && [ -n "$DOCKER_IMAGE" ]; }; then
    echo "ERROR: set exactly one of CONTAINER_NAME and DOCKER_IMAGE." >&2
    exit 1
fi

# Match the README and pass all options explicitly to avoid inheriting stale container settings.
export USE_SAIL="${USE_SAIL:-0}" USE_PPU="${USE_PPU:-1}" USE_CUDA="${USE_CUDA:-1}"
export USE_PCCL="${USE_PCCL:-0}" USE_NCCL="${USE_NCCL:-1}" USE_SYSTEM_NCCL="${USE_SYSTEM_NCCL:-1}"
export USE_FLASH_ATTENTION="${USE_FLASH_ATTENTION:-1}"
export USE_FLEX_FLASH_ATTENTION="${USE_FLEX_FLASH_ATTENTION:-0}" USE_ELEMENTWISE_OPT="${USE_ELEMENTWISE_OPT:-0}"
export BUILD_TEST="${BUILD_TEST:-1}" MAX_JOBS="${MAX_JOBS:-128}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.0a;8.9}"
export TORCH_COMPAT_INPLACE="${TORCH_COMPAT_INPLACE:-1}"
export TORCH_BUILD_DIR="${TORCH_BUILD_DIR:-build}" TORCH_WHEEL_DIR="${TORCH_WHEEL_DIR:-dist}"
export PYTORCH_BUILD_VERSION="${PYTORCH_BUILD_VERSION:-2.15.0}" PYTORCH_BUILD_NUMBER="${PYTORCH_BUILD_NUMBER:-0}"
export NCCL_INCLUDE_DIR="${NCCL_INCLUDE_DIR:-/usr/local/pccl/nccl_wrapper/include}"
export NCCL_LIB_DIR="${NCCL_LIB_DIR:-/usr/local/pccl/nccl_wrapper/lib}"
export NCCL_PACKAGE_URL="${NCCL_PACKAGE_URL:-}"
export NCCL_PACKAGE_SHA256="${NCCL_PACKAGE_SHA256:-7a19f31f627dc4633c87ac9364f07def105bcbdf82ed9af867a5e505c5bcb384}"
export PIP_INDEX_URL="${PIP_INDEX_URL:-https://pypi.org/simple}" CMAKE_ARGS="${CMAKE_ARGS:-}"
export RUN_GPU_TESTS="${RUN_GPU_TESTS:-1}" CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
if [ "$RUN_GPU_TESTS" != 0 ] && [ "$RUN_GPU_TESTS" != 1 ]; then
    echo "ERROR: RUN_GPU_TESTS must be 0 or 1." >&2
    exit 1
fi
ENV_ARGS=()
for name in USE_SAIL USE_PPU USE_CUDA USE_PCCL USE_NCCL USE_SYSTEM_NCCL \
    USE_FLASH_ATTENTION USE_FLEX_FLASH_ATTENTION USE_ELEMENTWISE_OPT BUILD_TEST MAX_JOBS \
    TORCH_CUDA_ARCH_LIST TORCH_COMPAT_INPLACE TORCH_BUILD_DIR TORCH_WHEEL_DIR \
    PYTORCH_BUILD_VERSION PYTORCH_BUILD_NUMBER NCCL_INCLUDE_DIR NCCL_LIB_DIR \
    NCCL_PACKAGE_URL NCCL_PACKAGE_SHA256 PIP_INDEX_URL CMAKE_ARGS RUN_GPU_TESTS CUDA_VISIBLE_DEVICES; do
    ENV_ARGS+=(-e "$name=${!name}")
done
BUILD_LOG="${BUILD_LOG:-$PYTORCH_DIR/compile.log}"
BUILD_SCRIPT="$(mktemp "${TMPDIR:-/tmp}/compat_build.XXXXXX.sh")"
trap 'rm -f "$BUILD_SCRIPT"' EXIT

INNER=$(cat <<'IBSEOF'
#!/usr/bin/env bash
set -eo pipefail
SRC="$PYTORCH_DIR"
cd "$SRC"
unset PYTHONPATH TORCH_COMPAT_DERIVED_DIR
printf 'sources=%s architectures=%s build_dir=%s wheel_dir=%s\n' \
    "$SRC" "$TORCH_CUDA_ARCH_LIST" "$TORCH_BUILD_DIR" "$TORCH_WHEEL_DIR"

# Allow in-place incremental builds, but reject mismatched architecture caches without removing old artifacts.
python3 -I - <<'PY'
import os
from pathlib import Path
cache = Path(os.environ['TORCH_BUILD_DIR']) / 'CMakeCache.txt'
if cache.exists():
    entries = [line.split('=', 1)[1] for line in cache.read_text().splitlines()
               if line.startswith('TORCH_CUDA_ARCH_LIST:')]
    expected = set(os.environ['TORCH_CUDA_ARCH_LIST'].replace(' ', ';').split(';')) - {''}
    actual = set(entries[0].replace(' ', ';').split(';')) - {''} if entries else set()
    if actual != expected:
        raise SystemExit(f'Build cache architecture mismatch: {actual} != {expected}; '
                         'preserve the old build directory or explicitly set TORCH_BUILD_DIR first.')
PY
shopt -s nullglob
WHEELS=("$TORCH_WHEEL_DIR"/torch-*.whl)
if [ "${#WHEELS[@]}" -ne 0 ]; then
    echo "ERROR: $TORCH_WHEEL_DIR already contains Torch wheels; preserve existing artifacts first." >&2
    exit 1
fi

echo "=== Install build dependencies ==="
export DEBIAN_FRONTEND=noninteractive PIP_BREAK_SYSTEM_PACKAGES=1
apt-get update
apt-get install -y --no-install-recommends \
    build-essential ca-certificates git ccache cmake ninja-build patch pkg-config curl \
    python3-dev libffi-dev libssl-dev libopenblas-dev libjpeg-dev libpng-dev \
    libgflags-dev libgoogle-glog-dev libprotobuf-dev protobuf-compiler libsndfile1-dev
python3 -m pip install 'numpy<2' 'scikit-build-core>=1.0' \
    'setuptools>=77.0.3,<82' 'sympy>=1.13.3' 'networkx>=2.5.1' \
    filelock jinja2 'fsspec>=0.8.5' pyyaml six requests pytest pytest-timeout
python3 -m pip install --ignore-installed 'packaging>=24.2' 'typing-extensions>=4.15,<5'
python3 -m pip install 'intel-openmp==2021.1.1' 'tbb==2021.1.1'
python3 -m pip check

# Use the bundled NCCL wrapper by default; verify the package before installing an explicit URL.
if [ -n "$NCCL_PACKAGE_URL" ]; then
    tmp="$(mktemp -d)"
    curl -fL --retry 3 --retry-delay 2 --max-time 900 "$NCCL_PACKAGE_URL" -o "$tmp/pccl.tar.gz"
    echo "$NCCL_PACKAGE_SHA256  $tmp/pccl.tar.gz" | sha256sum -c -
    tar xzf "$tmp/pccl.tar.gz" -C /usr/local
    rm -rf "$tmp"
fi
source /usr/local/PPU_SDK/envsetup.sh
source /usr/local/pccl/envsetup.sh
export CUDA_HOME=/usr/local/PPU_SDK/CUDA_SDK
export CUDA_PATH="$CUDA_HOME" CUDA_TOOLKIT_ROOT_DIR="$CUDA_HOME"
export CUDACXX="$CUDA_HOME/bin/nvcc" PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$NCCL_LIB_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
test -f "$NCCL_INCLUDE_DIR/nccl.h"
test -e "$NCCL_LIB_DIR/libnccl.so"
SIX_SOURCE_DIR="$(python3 -I -c 'from pathlib import Path; import six; print(Path(six.__file__).parent)')"
test -f "$SIX_SOURCE_DIR/six.py"
export CMAKE_ARGS="${CMAKE_ARGS:+$CMAKE_ARGS }-DPYTHON_SIX_SOURCE_DIR=$SIX_SOURCE_DIR"
set -u
python3 --version
cmake --version
ninja --version
"$CUDACXX" --version

echo "=== Convert sources and build the wheel ==="
python3 -m tools.cudafy_compat --inplace
python3 -m pip wheel . -v --no-build-isolation --no-deps --no-cache-dir \
    -C "build-dir=$TORCH_BUILD_DIR" --wheel-dir "$TORCH_WHEEL_DIR"
WHEELS=("$TORCH_WHEEL_DIR"/torch-*.whl)
test "${#WHEELS[@]}" -eq 1
test -f "${WHEELS[0]}"
echo "=== Install and verify architectures ==="
python3 -m pip install --force-reinstall --no-deps "${WHEELS[0]}"
python3 -m pip check
unset PYTHONPATH
python3 -I - <<'PY'
import os
import torch
print(torch.__version__, torch.version.cuda, torch.__file__)
assert torch.__version__ == os.environ['PYTORCH_BUILD_VERSION']
assert torch.version.cuda == '13.0' and torch.cuda._is_compiled()
expected = set()
for arch in os.environ['TORCH_CUDA_ARCH_LIST'].replace(' ', ';').split(';'):
    if arch:
        code = arch.removesuffix('+PTX').replace('.', '')
        expected.add('sm_' + code)
        if arch.endswith('+PTX'):
            expected.add('compute_' + code)
actual = set(torch.cuda.get_arch_list())
print('Compiled architectures:', sorted(actual))
assert actual == expected, (actual, expected)
a = torch.arange(16, dtype=torch.float32).reshape(4, 4).requires_grad_()
(a @ a.T).sum().backward()
assert torch.isfinite(a.grad).all()
print('Installation / architectures / CPU forward and backward: OK')
PY

if [ "$RUN_GPU_TESTS" = 1 ]; then
    echo "=== GPU smoke tests: use an idle device with a matching architecture ==="
    ppu-smi
    timeout -k 10s 180s python3 -I - <<'PY'
import os
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
assert torch.cuda.is_available()
print('Device:', torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
a = torch.randn(64, 64, device='cuda')
assert torch.isfinite(a @ a.T).all()
if os.environ['USE_FLASH_ATTENTION'].lower() in ('1', 'on', 'true', 'yes'):
    q, k, v = [torch.randn(1, 8, 128, 64, device='cuda', dtype=torch.bfloat16,
                          requires_grad=True) for _ in range(3)]
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    out.sum().backward()
    torch.cuda.synchronize()
    assert torch.isfinite(out).all()
    assert all(x.grad is not None and torch.isfinite(x.grad).all() for x in (q, k, v))
    print('matmul / Flash forward / backward: OK')
else:
    torch.cuda.synchronize()
    print('matmul: OK; Flash tests skipped (USE_FLASH_ATTENTION is disabled)')
PY
else
    echo "GPU validation incomplete: RUN_GPU_TESTS=0; only installation, architecture, and CPU checks completed."
fi
echo "Build and checks completed; smoke tests do not replace full unit tests or hardware validation on other target architectures."
IBSEOF
)
cat > "$BUILD_SCRIPT" <<< "$INNER"
chmod +x "$BUILD_SCRIPT"

if [ -n "$CONTAINER_NAME" ]; then
    echo "Build in existing container: $CONTAINER_NAME"
    docker cp "$BUILD_SCRIPT" "$CONTAINER_NAME:/tmp/compat-build.sh"
    docker exec "${ENV_ARGS[@]}" -e "PYTORCH_DIR=$CONTAINER_PYTORCH_DIR" \
        "$CONTAINER_NAME" bash /tmp/compat-build.sh 2>&1 | tee "$BUILD_LOG"
else
    echo "Build in the original directory using SDK image: $DOCKER_IMAGE"
    DEVICE_ARGS=()
    for device in /dev/alixpu* /dev/alixpu-caps/* /dev/alixpu-caps-imex-channels/*; do
        if [ -c "$device" ]; then DEVICE_ARGS+=(--device "$device"); fi
    done
    # Mount the parent repository so submodule Git objects remain accessible; do not copy or reset sources.
    docker run --rm --entrypoint /bin/bash --shm-size=8g \
        "${DEVICE_ARGS[@]}" \
        -v "$REPO_ROOT:$REPO_ROOT" -v "$PYTORCH_DIR:$PYTORCH_DIR" \
        -v "$BUILD_SCRIPT:/tmp/compat-build.sh:ro" \
        "${ENV_ARGS[@]}" -e "PYTORCH_DIR=$PYTORCH_DIR" \
        "$DOCKER_IMAGE" /tmp/compat-build.sh 2>&1 | tee "$BUILD_LOG"
fi

echo ""
echo "Build log: $BUILD_LOG"
