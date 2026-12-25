# 1. Initialize submodules before Docker sends the build context.
git submodule sync
git submodule update --init --recursive

# 2. Configure the build environment
source /usr/local/PPU_SDK/envsetup.sh
source /usr/local/pccl/envsetup.sh
export NCCL_INCLUDE_DIR="${NCCL_HOME}/include"
export NCCL_LIB_DIR="${NCCL_HOME}/lib"

# 3.Install build dependencies
pip install -r requirements.txt
pip install numpy==2.1.0
export TORCH_CUDA_ARCH_LIST="8.0a;8.9"
export MAX_JOBS=128
# 4. Build the wheel package. NCCL_INCLUDE_DIR and NCCL_LIB_DIR are exported
# by the selected artifact-version configuration above.
PYTORCH_VERSION=2.13.0 \
PYTORCH_BUILD_VERSION=2.13.0 \
PYTORCH_BUILD_NUMBER=0 \
USE_FLASH_ATTENTION=True \
USE_MEM_EFF_ATTENTION=True \
USE_NCCL=True \
USE_DISTRIBUTED=True \
USE_SYSTEM_NCCL=1 \
BUILD_CAFFE2=False \
BUILD_TEST=True \
python3 setup.py bdist_wheel