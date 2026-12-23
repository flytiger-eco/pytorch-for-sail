// Host-side admission wrapper for the PPU0015 bf16 grouped GEMM fast path.
// Compiled by the normal CXX compiler (the device launcher lives in
// PPUGroupedMM.cu, compiled by hgcc). Admission mirrors the verified Track B
// bridge (ut/grouped_gemm/trackb/gg_ppu0015.py::_fast_ok); unmatched calls
// return false so GroupedBlas.cpp keeps the native routing/fallback.

#include <ATen/native/cuda/ppu_opt_grouped_mm_kernels/PPUGroupedMM.h>

// PPU_GROUPED_MM_NO_DEVICE is set by CMake when USE_PPU_GROUPED_MM is OFF (no
// hgcc device object is built, so the launcher symbol is unavailable).
#if defined(USE_PPU) && !defined(PPU_GROUPED_MM_NO_DEVICE)

#include <ATen/cuda/CUDAContext.h>
#include <ATen/ops/empty.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/util/env.h>

#include <limits>

namespace at::native::ppu_grouped_mm {

// C bridge implemented in the hgcc-compiled TU (hggc runtime layer).
extern "C" int ppu_gg_grouped_mm_bf16(
    const void* A, const void* B, void* D, const int32_t* offs,
    int G, int N, int K, int64_t ldD, void* workspace,
    int device_id, int cu_count, void* stream);

namespace {

constexpr int64_t kPerGroup = 88;

bool admission_ok(
    const Tensor& mat_a, const Tensor& mat_b, const Tensor& offs,
    const Tensor& out) {
  // bf16 in / bf16 out only (fp16/fp8 keep the native routing).
  if (!mat_a.is_cuda() || !mat_b.is_cuda() || !out.is_cuda() ||
      mat_a.scalar_type() != at::kBFloat16 ||
      mat_b.scalar_type() != at::kBFloat16 || out.scalar_type() != at::kBFloat16) {
    return false;
  }
  if (mat_a.dim() != 2 || mat_b.dim() != 3) {
    return false;
  }
  const int64_t M = mat_a.size(0);
  const int64_t K = mat_a.size(1);
  const int64_t G = mat_b.size(0);
  const int64_t N = mat_b.size(2);
  if (mat_b.size(1) != K || G <= 0 || G > 1024 || M <= 0 ||
      K <= 0 || N <= 0 || M > std::numeric_limits<int32_t>::max() ||
      K > std::numeric_limits<int>::max() ||
      N > std::numeric_limits<int>::max()) {
    return false;
  }
  // Match the _native BF16 gate: cuBLAS is faster for this shape.
  if (G == 8 && M == 4096 && N == 4096 && K == 1536) {
    return false;
  }
  if (offs.dim() != 1 || offs.numel() != G || offs.scalar_type() != at::kInt) {
    return false;
  }
  if (!offs.is_cuda() || !offs.is_contiguous()) {
    return false;
  }
  // A [M,K] row-major contiguous; B [G,K,N] col-major per group (K contiguous,
  // i.e. [G,N,K] storage transposed); D row-major with padded row stride.
  if (mat_a.strides() != c10::IntArrayRef({K, 1})) {
    return false;
  }
  if (mat_b.strides() != c10::IntArrayRef({K * N, 1, K})) {
    return false;
  }
  if (K % 8 != 0 || N % 8 != 0) {
    return false;
  }
  if (mat_a.device() != mat_b.device() || mat_a.device() != offs.device() ||
      mat_a.device() != out.device()) {
    return false;
  }
  if (out.dim() != 2 || out.size(0) != M || out.size(1) != N ||
      out.stride(1) != 1 || out.stride(0) < N || out.stride(0) % 8 != 0 ||
      reinterpret_cast<uintptr_t>(mat_a.const_data_ptr()) % 16 != 0 ||
      reinterpret_cast<uintptr_t>(mat_b.const_data_ptr()) % 16 != 0 ||
      reinterpret_cast<uintptr_t>(out.const_data_ptr()) % 16 != 0) {
    return false;
  }
  // sm8.9 (PPU0015) only; the kernel is compiled for ppu_15.
  const auto* props = at::cuda::getCurrentDeviceProperties();
  if (props->major != 8 || props->minor != 9) {
    return false;
  }
  return true;
}

} // namespace

bool try_grouped_mm_bf16(
    const Tensor& mat_a,
    const Tensor& mat_b,
    const Tensor& offs,
    Tensor& out) {
  // Ops-level kill switch (mirrors TORCH_DISABLE_NATIVE_JIT for the _native path).
  static const bool disabled =
      c10::utils::check_env("TORCH_PPU_GROUPED_MM_DISABLE").value_or(false);
  if (disabled || !mat_a.is_cuda()) {
    return false;
  }
  const c10::cuda::CUDAGuard device_guard(mat_a.device());
  if (!admission_ok(mat_a, mat_b, offs, out)) {
    return false;
  }
  const int64_t K = mat_a.size(1);
  const int64_t G = mat_b.size(0);
  const int64_t N = mat_b.size(2);
  Tensor workspace = at::empty({G * kPerGroup}, mat_a.options().dtype(at::kByte));
  const auto* props = at::cuda::getCurrentDeviceProperties();
  const int rc = ppu_gg_grouped_mm_bf16(
      mat_a.const_data_ptr(), mat_b.const_data_ptr(), out.mutable_data_ptr(),
      offs.const_data_ptr<int32_t>(),
      static_cast<int>(G), static_cast<int>(N), static_cast<int>(K),
      out.stride(0), workspace.mutable_data_ptr(),
      mat_a.get_device(), props->multiProcessorCount,
      reinterpret_cast<void*>(
          c10::cuda::getCurrentCUDAStream(mat_a.get_device()).stream()));
  TORCH_CHECK(rc == 0, "ppu_grouped_mm: launcher returned ", rc);
  return true;
}

} // namespace at::native::ppu_grouped_mm

#else // USE_PPU not defined, or the device object is not built

namespace at::native::ppu_grouped_mm {
bool try_grouped_mm_bf16(const Tensor&, const Tensor&, const Tensor&, Tensor&) {
  return false;
}
} // namespace at::native::ppu_grouped_mm

#endif // USE_PPU