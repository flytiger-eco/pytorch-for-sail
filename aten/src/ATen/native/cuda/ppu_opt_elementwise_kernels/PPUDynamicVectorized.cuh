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
#include <limits>
#include <tuple>
#include <utility>

// This namespace must stay outside the opt-in PPU registration filter.
namespace at::native::ppu_dynamic_vectorized_opt {

constexpr int kThreads = 512;
constexpr int kPacksPerThread = 2;
constexpr int64_t kMinOperandBytes = int64_t{256} << 20;

template <int vec_size, size_t arg_index, typename args_t>
__device__ inline void load_tile_arg(args_t* args, const char* data, int64_t offset) {
  using scalar_t = std::tuple_element_t<arg_index, args_t>;
  const auto* from = reinterpret_cast<const scalar_t*>(data) + offset;
  const int thread_idx = threadIdx.x;
  #pragma unroll
  for (int pack = 0; pack < kPacksPerThread; ++pack) {
    auto v = memory::load_vector<vec_size>(from, thread_idx + pack * kThreads);
    #pragma unroll
    for (int lane = 0; lane < vec_size; ++lane) {
      std::get<arg_index>(args[pack * vec_size + lane]) = v.val[lane];
    }
  }
}

template <int vec_size, typename func_t, typename array_t, size_t... Is>
__device__ inline void apply_tile(
    func_t f, const array_t& data, int64_t tile, std::index_sequence<Is...>) {
  using traits = function_traits<func_t>;
  using return_t = typename traits::result_type;
  constexpr int elems_per_thread = kPacksPerThread * vec_size;
  const int64_t offset = tile * (kThreads * elems_per_thread);
  typename traits::ArgsTuple args[elems_per_thread];
  return_t results[elems_per_thread];

  (load_tile_arg<vec_size, Is>(args, data[Is + 1], offset), ...);
  #pragma unroll
  for (int i = 0; i < elems_per_thread; ++i) {
    results[i] = std::apply(f, args[i]);
  }

  using vec_t = memory::aligned_vector<return_t, vec_size>;
  auto* to = reinterpret_cast<vec_t*>(reinterpret_cast<return_t*>(data[0]) + offset);
  const int thread_idx = threadIdx.x;
  #pragma unroll
  for (int pack = 0; pack < kPacksPerThread; ++pack) {
    vec_t v;
    for (int lane = 0; lane < vec_size; ++lane) {
      v.val[lane] = results[pack * vec_size + lane];
    }
    to[thread_idx + pack * kThreads] = v;
  }
}

template <int vec_size, typename func_t, typename array_t>
C10_LAUNCH_BOUNDS_1(kThreads)
__global__ void vectorized_elementwise_two_pack_kernel(
    unsigned tiles, func_t f, array_t data, unsigned* next_tile) {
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
    apply_tile<vec_size>(
        f, data, int64_t{tile}, std::make_index_sequence<function_traits<func_t>::arity>{});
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
    const bool supported_arch =
        (props->major == 8 && props->minor == 9) ||
        (props->major == 9 && props->minor == 0);
    if (!supported_arch ||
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

} // namespace at::native::ppu_dynamic_vectorized_opt

#endif
