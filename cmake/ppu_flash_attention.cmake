# PPU modification (included from caffe2/CMakeLists.txt only under USE_PPU)
# Note [Flash Attention PPU shared library]
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# Builds the FA v2.7.2 kernels (third_party/flash-attention submodule,
# t-head fork, official pin 7fe24f8) plus csrc/flash_attn/flash_api.cpp as a
# standalone shared library libflash_attention_ppu.so, following the
# xformers_ppu precedent (third_party/xformers/CMakeLists.txt):
#
#   * torch_cuda links this so directly (DT_NEEDED) via
#     ATen_CUDA_DEPENDENCY_LIBS (hook in aten/src/ATen/CMakeLists.txt);
#     the four pytorch_flash::mha_* call sites in attention.cu /
#     attention_backward.cu are unchanged.
#   * this so deliberately does NOT link libtorch_cuda: its undefined
#     at::/c10::/torch:: symbols resolve at load time against the libtorch
#     closure already in the process (same contract as xformers_ppu).
#   * kernel-side cutlass3/cute headers come from the nested
#     csrc/actlize submodule bundled with the FA pin (t-head/actlize
#     v1.0.0 line), NOT from third_party/cutlass (community
#     NVIDIA 4.4.2 used by torch_cuda).
#   * a link-time version script (cmake/ppu_fa_exports.map) exports ONLY
#     the four pytorch_flash::mha_* families and localizes everything else
#     (all actlize/cutlass/cute weak template symbols), preventing any
#     symbol interposition with the community cutlass inside torch_cuda.
#     Exact mangled-length prefixes are used on purpose: a substring glob
#     like *mha_fwd* would also export the internal run_mha_fwd/run_mha_bwd
#     launchers from flash_api.cpp.
#
# The submodule ships in PPU-original form; setup.py converts it IN PLACE
# with third_party/cudafy-for-sail (and applies the namespace_config
# patch) before cmake configure runs.

if(NOT USE_PPU OR NOT USE_FLASH_ATTENTION)
  return()
endif()

set(PPU_FA_ROOT "${PROJECT_SOURCE_DIR}/third_party/flash-attention")
set(PPU_FA_CSRC "${PPU_FA_ROOT}/csrc")

# Kernel sources: all flash_attn/src/*.cu except hdim224 (FA v2.7.2 lacks
# the hdim224 function definitions; migrated from the old PPU hdim224
# exclusion in aten/src/ATen/CMakeLists.txt).  94 -> 84 TUs.
file(GLOB ppu_fa_kernels_cu CONFIGURE_DEPENDS
     "${PPU_FA_CSRC}/flash_attn/src/*.cu")
file(GLOB _ppu_fa_hdim224_cu
     "${PPU_FA_CSRC}/flash_attn/src/*hdim224*.cu")
list(REMOVE_ITEM ppu_fa_kernels_cu ${_ppu_fa_hdim224_cu})
list(LENGTH ppu_fa_kernels_cu _ppu_fa_num_kernels)
message(STATUS "flash_attention_ppu: ${_ppu_fa_num_kernels} kernel TUs + flash_api.cpp")

add_library(flash_attention_ppu SHARED
    ${ppu_fa_kernels_cu}
    ${PPU_FA_CSRC}/flash_attn/flash_api.cpp
)

set_target_properties(flash_attention_ppu PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    OUTPUT_NAME "flash_attention_ppu"   # SONAME libflash_attention_ppu.so
)

# FA-private include dirs.  actlize (nested submodule) provides the
# kernel-side cutlass3/cute headers; third_party/cutlass is deliberately
# NOT on this path.
target_include_directories(flash_attention_ppu PRIVATE
    ${PPU_FA_CSRC}
    ${PPU_FA_CSRC}/flash_attn/src
    ${PPU_FA_CSRC}/actlize/include
)

# Torch headers, copied from the xformers_ppu pattern
# (third_party/xformers/CMakeLists.txt).  The autograd generated files are
# needed by torch/types.h; ATen codegen output lives in the build tree.
target_include_directories(flash_attention_ppu SYSTEM PRIVATE
    ${CMAKE_SOURCE_DIR}/aten/src
    ${CMAKE_BINARY_DIR}/aten/src
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_BINARY_DIR}
    ${CMAKE_SOURCE_DIR}/torch/csrc/api/include
    ${CMAKE_SOURCE_DIR}/torch/csrc/autograd/generated
)

# flash_api.cpp is a pure CXX host TU including c10/cuda/CUDAGuard.h etc.,
# which need cuda_runtime_api.h (xformers_ppu compiles only .cu and gets
# this from the CUDA compiler implicitly; same need handled by
# cmake/flex_flash_attention.cmake for its host API TU).
if(CUDA_TOOLKIT_INCLUDE)
  target_include_directories(flash_attention_ppu SYSTEM PRIVATE
      ${CUDA_TOOLKIT_INCLUDE})
endif()

# PPU library search paths (xformers_ppu pattern).  Nothing is linked
# against them here; the actual torch_cuda link happens in ATen/caffe2.
if(DEFINED ENV{PPU_HOME})
  set(PPU_FA_PPU_HOME $ENV{PPU_HOME})
else()
  get_filename_component(PPU_FA_PPU_HOME ${PPU_FA_ROOT} DIRECTORY)
endif()
if(USE_FAKEDRIVER)
  set(PPU_FA_PPU_LIB_PATHS ${PPU_FA_PPU_HOME}/behavior_model/build)
else()
  set(PPU_FA_PPU_LIB_PATHS
      ${PPU_FA_PPU_HOME}/behavior_model/build
      ${PPU_FA_PPU_HOME}/hggc/build
      ${PPU_FA_PPU_HOME}/umd/src/build)
endif()
target_link_directories(flash_attention_ppu PRIVATE ${PPU_FA_PPU_LIB_PATHS})

# Macros previously applied to the FA TUs inside torch_cuda
# (caffe2/CMakeLists.txt FLASH_NAMESPACE block + PPU_OPTION -D flags).
# USE_PYTORCH_SDPA is already global.
target_compile_definitions(flash_attention_ppu PRIVATE
    USE_PPU
    USE_AIU
    FLASH_NAMESPACE=pytorch_flash
    FLASHATTENTION_DISABLE_ALIBI
    FLASHATTENTION_DISABLE_SOFTCAP
    UNFUSE_FMA
)

# Full migration of the old per-file PPU_OPTION flags
# (caffe2/CMakeLists.txt, set_source_files_properties on the FA .cu list).
# CUDA-language only: the old COMPILE_FLAGS applied to the kernel .cu TUs
# only, flash_api.cpp was compiled with the regular CXX flags.  Keep the
# FA-original -ppu-max-vreg-count=255 from the old PPU_OPTION string.
# SHELL: group is REQUIRED: plain list items go through CMake's compile
# option de-duplication, which collapses the repeated -mllvm prefixes to
# a single one and leaves the following -ppu-* flags bare (forwarded to
# the host g++ -> "unrecognized command-line option").  A SHELL group is
# de-duplicated as a whole, preserving every -mllvm/-ppu-* pair verbatim,
# matching the old raw COMPILE_FLAGS string semantics.
target_compile_options(flash_attention_ppu PRIVATE
    "$<$<COMPILE_LANGUAGE:CUDA>:SHELL:-O3 -std=c++17 -U__CUDA_NO_HALF_OPERATORS__ -U__CUDA_NO_HALF_CONVERSIONS__ -U__CUDA_NO_HALF2_OPERATORS__ -U__CUDA_NO_BFLOAT16_CONVERSIONS__ -mllvm -ppu-max-vreg-count=255 -mllvm -ppu-sink-matrix-addr=true -mllvm -ppu-max-alloca-byte-size=320 -mllvm -ppu-sink-async-addr=true -mllvm -ppu-sink-load-addr=true -mllvm -ppu-sink-store-addr=true -mllvm -ppu-alloca-half-ldst-simplify=true --expt-relaxed-constexpr --expt-extended-lambda --use_fast_math>"
)
set_target_properties(flash_attention_ppu PROPERTIES CXX_STANDARD 17)

# The kernel TUs used to receive TORCH_ASSERT_NO_OPERATORS through
# ATen_ATTENTION_KERNEL_SRCS in caffe2/CMakeLists.txt; keep that contract
# now that they no longer compile inside torch_cuda.
set_property(SOURCE ${ppu_fa_kernels_cu} APPEND
    PROPERTY COMPILE_DEFINITIONS "TORCH_ASSERT_NO_OPERATORS")

# Generated-header ordering: flash_api.cpp needs ATen codegen headers
# (Register/DispatchKey/Functions) and torch autograd generated headers.
# generate-torch-sources alone only covers the autograd products
# (precedent: cmake/flex_flash_attention.cmake DEPENDS list).
add_dependencies(flash_attention_ppu
    ATEN_CPU_FILES_GEN_TARGET
    ATEN_CUDA_FILES_GEN_TARGET
    generate-torch-sources
)

# Symbol scope: export only pytorch_flash::mha_* (see the map file),
# localize all static-archive symbols as a second belt.  LINK_DEPENDS so
# editing the map triggers a relink.  $ORIGIN RPATH is provided globally
# by cmake/Dependencies.cmake.
set(_ppu_fa_exports_map "${CMAKE_CURRENT_LIST_DIR}/ppu_fa_exports.map")
target_link_options(flash_attention_ppu PRIVATE
    "-Wl,--version-script=${_ppu_fa_exports_map}"
    "-Wl,--exclude-libs,ALL"
)
set_property(TARGET flash_attention_ppu APPEND
    PROPERTY LINK_DEPENDS "${_ppu_fa_exports_map}")

# Install next to libtorch; the wheel's lib/*.so* package_data picks it up.
# EXPORT Caffe2Targets is required because torch_cuda (in that export set)
# links this target (same reason as xformers_ppu).
install(TARGETS flash_attention_ppu
    EXPORT Caffe2Targets
    LIBRARY DESTINATION "${TORCH_INSTALL_LIB_DIR}"
    ARCHIVE DESTINATION "${TORCH_INSTALL_LIB_DIR}"
)

message(STATUS
        "flash_attention_ppu: building libflash_attention_ppu.so "
        "(direct-linked into torch_cuda, exports pytorch_flash::mha_* only)")