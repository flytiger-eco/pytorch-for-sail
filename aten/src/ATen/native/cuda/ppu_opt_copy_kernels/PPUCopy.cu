#include <ATen/native/cuda/ppu_opt_copy_kernels/PPUCopy.h>

#include <ATen/TensorIterator.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/native/cuda/MemoryAccess.cuh>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/util/BFloat16.h>

#include <cstdint>

namespace at::native {
namespace {

constexpr int kBf16CopyThreads = 128;
constexpr int kBf16CopyStripe = 32;
constexpr int kBf16CopyBlockElements = kBf16CopyThreads * 8;
constexpr int64_t kBf16CopyMinElements = 8 * 1024 * 1024;

__device__ __forceinline__ uint32_t pack_bfloat16(uint32_t a, uint32_t b) {
  const at::BFloat16 lo(__uint_as_float(a));
  const at::BFloat16 hi(__uint_as_float(b));
  return lo.x | (static_cast<uint32_t>(hi.x) << 16);
}

__device__ __forceinline__ void store_bfloat16_vector(at::BFloat16* dst, uint4 value) {
  memory::Vec<8> packed;
  packed.u32[0] = pack_bfloat16(value.x, value.y);
  packed.u32[1] = pack_bfloat16(value.z, value.w);
  memory::st_vec<8>(dst, packed);
}

__global__ __launch_bounds__(kBf16CopyThreads) void ppu_fp32_to_bf16_striped_kernel(
    const float* __restrict__ src,
    at::BFloat16* __restrict__ dst,
    uint32_t numel) {
  const uint32_t base = blockIdx.x * kBf16CopyBlockElements;
  const uint32_t thread = threadIdx.x;
  if (numel - base >= kBf16CopyBlockElements) {
    // Each 16-byte load instruction addresses consecutive vectors across a stripe.
    const uint32_t first = base / 4 + thread + (thread & ~(kBf16CopyStripe - 1));
    const uint32_t second = first + kBf16CopyStripe;
    const auto* vectors = reinterpret_cast<const uint4*>(src);
    const uint4 a = vectors[first];
    const uint4 b = vectors[second];
    store_bfloat16_vector(dst + 4 * first, a);
    store_bfloat16_vector(dst + 4 * second, b);
  } else {
#pragma unroll
    for (uint32_t i = 0; i < 8; ++i) {
      const uint32_t index = base + thread + i * kBf16CopyThreads;
      if (index < numel) {
        dst[index] = at::BFloat16(src[index]);
      }
    }
  }
}

} // namespace

bool try_ppu_fp32_to_bf16_striped(TensorIteratorBase& iter) {
  const auto numel = iter.numel();
  if (numel < kBf16CopyMinElements || !iter.is_contiguous() ||
      iter.device(0) != iter.device(1) || !iter.can_use_32bit_indexing()) {
    return false;
  }
  const auto* src = static_cast<const float*>(iter.data_ptr(1));
  auto* dst = static_cast<at::BFloat16*>(iter.data_ptr(0));
  if (reinterpret_cast<std::uintptr_t>(src) % 16 != 0 ||
      reinterpret_cast<std::uintptr_t>(dst) % 8 != 0) {
    return false;
  }
  const auto* prop = at::cuda::getCurrentDeviceProperties();
  const bool supported_arch = (prop->major == 8 && prop->minor == 9) ||
      (prop->major == 9 && prop->minor == 0);
  if (!supported_arch) {
    return false;
  }
  const auto blocks = (numel + kBf16CopyBlockElements - 1) / kBf16CopyBlockElements;
  ppu_fp32_to_bf16_striped_kernel<<<blocks, kBf16CopyThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
      src, dst, static_cast<uint32_t>(numel));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return true;
}

} // namespace at::native
