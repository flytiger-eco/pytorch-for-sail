#pragma once

#if defined(USE_PPU) && !defined(USE_ROCM)

#include <ATen/cuda/CUDAContext.h>
#include <ATen/detail/FunctionTraits.h>
#include <ATen/native/TensorIterator.h>
#include <ATen/native/TensorIteratorDynamicCasting.h>
#include <ATen/native/cuda/MemoryAccess.cuh>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGraphsC10Utils.h>
#include <c10/macros/Macros.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <tuple>
#include <utility>

namespace at::native {

template <typename func_t, typename policy_t, typename index_t>
__device__ inline void elementwise_kernel_helper_at(
    func_t f, policy_t policy, index_t idx);

// This namespace must stay outside the opt-in PPU registration filter.
namespace ppu_v900p_vectorized {

constexpr int kThreads = 512;
constexpr int kPacksPerThread = 2;
constexpr int64_t kMinOperandBytes = int64_t{256} << 20;

template <int vec_size, typename func_t, typename array_t>
C10_LAUNCH_BOUNDS_1(kThreads)
__global__ void vectorized_elementwise_two_pack_kernel(
    unsigned tiles, func_t f, array_t data, unsigned* next_tile) {
  using policy_t = memory::policies::vectorized<
      vec_size, array_t, kPacksPerThread * vec_size, kThreads>;
  __shared__ unsigned assigned;
  for (unsigned tile = blockIdx.x;;) {
    if (next_tile != nullptr) {
      if (threadIdx.x == 0) {
        assigned = atomicAdd(next_tile, 1u);
      }
      __syncthreads();
      tile = assigned;
    }
    if (tile >= tiles) {
      return;
    }
    elementwise_kernel_helper_at(f, policy_t(data), int64_t{tile});
    if (next_tile != nullptr) {
      // Do not overwrite assigned before every warp has read it.
      __syncthreads();
    } else {
      tile += gridDim.x;
    }
  }
}

template <typename traits, size_t... Is>
constexpr bool equal_operand_sizes(std::index_sequence<Is...>) {
  return ((sizeof(std::tuple_element_t<Is, typename traits::ArgsTuple>) ==
           sizeof(typename traits::result_type)) && ...);
}

template <typename func_t>
static inline bool try_launch(
    TensorIteratorBase& iter, const func_t& f, bool check_cast = true) {
  using traits = function_traits<func_t>;
  constexpr int out_size = sizeof(typename traits::result_type);
  // Each operand must supply exactly 16 bytes per vector with the same lane count.
  if constexpr (traits::arity == 0 ||
                (out_size != 2 && out_size != 4 && out_size != 8) ||
                !equal_operand_sizes<traits>(std::make_index_sequence<traits::arity>{})) {
    return false;
  } else {
    constexpr int vec_size = 16 / out_size;
    constexpr int tile_size = kThreads * kPacksPerThread * vec_size;
    const auto n = iter.numel();
    if (n < kMinOperandBytes / out_size || n % tile_size != 0 ||
        !iter.is_contiguous()) {
      return false;
    }
    const auto stream = at::cuda::getCurrentCUDAStream();
    const auto* props = at::cuda::getDeviceProperties(stream.device().index());
    if (std::strcmp(props->name, "ZW-V900P") != 0 ||
        (vec_size == 8 && props->major != 9 && props->major != 10) ||
        (check_cast && needs_dynamic_casting<func_t>::check(iter))) {
      return false;
    }

    std::array<char*, traits::arity + 1> data;
    for (int i = 0; i <= traits::arity; ++i) {
      data[i] = static_cast<char*>(iter.data_ptr(i));
    }
    if (memory::can_vectorize_up_to<func_t>(data) < vec_size) {
      return false;
    }
    const auto workers = 2 * props->multiProcessorCount;
    const auto tiles = n / tile_size;
    if (tiles > std::numeric_limits<unsigned>::max() - workers) {
      return false;
    }

    const auto out = reinterpret_cast<uintptr_t>(data[0]);
    for (int i = 1; i <= traits::arity; ++i) {
      const auto in = reinterpret_cast<uintptr_t>(data[i]);
      const auto in_size = iter.element_size(i);
      if ((out == in && out_size != in_size) ||
          (out < in && in - out < uint64_t(n) * out_size) ||
          (in < out && out - in < uint64_t(n) * in_size)) {
        return false;
      }
    }
    if (c10::cuda::captureStatusMayInitCtx(stream) != c10::cuda::CaptureStatus::None) {
      return false;
    }

    auto counter = c10::cuda::CUDACachingAllocator::get()->allocate(sizeof(unsigned));
    auto* next_tile = static_cast<unsigned*>(counter.get());
    C10_CUDA_CHECK(cudaMemsetAsync(next_tile, 0, sizeof(unsigned), stream));
    vectorized_elementwise_two_pack_kernel<vec_size><<<workers, kThreads, 0, stream>>>(
        static_cast<unsigned>(tiles), f, data, next_tile);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return true;
  }
}

} // namespace ppu_v900p_vectorized
} // namespace at::native

#endif
