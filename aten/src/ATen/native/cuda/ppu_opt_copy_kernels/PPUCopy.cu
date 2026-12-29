#include <ATen/native/cuda/ppu_opt_copy_kernels/PPUCopy.h>

#include <ATen/TensorIterator.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/detail/OffsetCalculator.cuh>
#include <ATen/native/cuda/MemoryAccess.cuh>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/util/BFloat16.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace at::native {
namespace {

bool ppu_copy_opt_enabled() {
  // Share the switch, not the M890-only elementwise registration gate.
  static const bool enabled = []() {
    const char* value = std::getenv("PYTORCH_ENABLE_PPU_ELEMENTWISE_OPT");
    return value != nullptr && std::strcmp(value, "1") == 0;
  }();
  return enabled;
}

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

constexpr uint32_t kUint8CopyThreads = 128;
constexpr uint32_t kUint8CopyWordsPerBlock = 2 * kUint8CopyThreads;
constexpr int64_t kUint8CopyWordBytes = sizeof(uint32_t);
constexpr int64_t kUint8CopyMinElements = 2 * 1024 * 1024;

__global__ __launch_bounds__(kUint8CopyThreads) void ppu_uint8_copy_vec4_kernel(
    uint32_t* dst,
    const uint32_t* src,
    uint32_t words,
    OffsetCalculator<2> offsets) {
  const uint32_t first = blockIdx.x * kUint8CopyWordsPerBlock + threadIdx.x;
#pragma unroll
  for (uint32_t i = 0; i < 2; ++i) {
    const uint32_t index = first + i * kUint8CopyThreads;
    if (index < words) {
      const auto offset = offsets.get(index);
      dst[offset[0]] = src[offset[1]];
    }
  }
}

constexpr uint32_t kUint8ReorderTilesPerBlock = 4;

__global__ __launch_bounds__(kUint8CopyThreads) void ppu_uint8_copy_tiled_reorder_kernel(
    const uint32_t* __restrict__ src,
    uint32_t* __restrict__ dst,
    uint32_t a_extent,
    uint32_t b_extent) {
  // Pad the C-word axis to reduce bank conflicts when gathering across E.
  __shared__ uint32_t tile[kUint8ReorderTilesPerBlock][4][4][9];
  const uint32_t a_tiles = a_extent / kUint8ReorderTilesPerBlock;
  const uint32_t b = blockIdx.x / a_tiles;
  const uint32_t a = (blockIdx.x % a_tiles) * kUint8ReorderTilesPerBlock;
  const uint32_t t = threadIdx.x;
  const uint32_t in_e = t >> 5;
  const uint32_t in_d = (t >> 3) & 3;
  const uint32_t in_c_word = t & 7;
  const auto* input = src + (b * a_extent * 4 + in_e * a_extent + a) * 32 + (t & 31);
#pragma unroll
  for (uint32_t i = 0; i < kUint8ReorderTilesPerBlock; ++i) {
    tile[i][in_e][in_d][in_c_word] = input[i * 32];
  }
  __syncthreads();

  const uint32_t out_d = t & 3;
  const uint32_t out_c_word = t >> 4;
  const uint32_t shift = ((t >> 2) & 3) * 8;
  auto* output = dst + (a * b_extent + b) * 128 + t;
#pragma unroll
  for (uint32_t i = 0; i < kUint8ReorderTilesPerBlock; ++i) {
    uint32_t word = 0;
#pragma unroll
    for (uint32_t e = 0; e < 4; ++e) {
      word |= ((tile[i][e][out_d][out_c_word] >> shift) & 0xffu) << (e * 8);
    }
    output[i * b_extent * 128] = word;
  }
}

} // namespace

bool try_ppu_uint8_copy(TensorIteratorBase& iter) {
  if (!ppu_copy_opt_enabled() || iter.numel() < kUint8CopyMinElements ||
      iter.ndim() < 2 || iter.ndim() > MAX_DIMS || iter.is_contiguous() ||
      iter.device(0) != iter.device(1) || !iter.can_use_32bit_indexing()) {
    return false;
  }
  const auto shape = iter.shape();
  const auto dst_strides = iter.strides(0);
  const auto src_strides = iter.strides(1);
  // TensorIterator order is [E,D,C,B,A]; source storage order is [B,E,A,D,C] (slow to fast).
  const bool tiled_reorder = iter.ndim() == 5 && shape[0] == 4 && shape[1] == 4 &&
      shape[2] == 32 && shape[4] % kUint8ReorderTilesPerBlock == 0 &&
      dst_strides[0] == 1 && dst_strides[1] == 4 && dst_strides[2] == 16 &&
      dst_strides[3] == 512 && dst_strides[4] == 512 * shape[3] &&
      src_strides[0] == 128 * shape[4] && src_strides[1] == 32 && src_strides[2] == 1 &&
      src_strides[3] == 512 * shape[4] && src_strides[4] == 128;
  if (!tiled_reorder) {
    if (shape[0] % kUint8CopyWordBytes != 0 || dst_strides[0] != 1 || src_strides[0] != 1) {
      return false;
    }
    for (const auto dim : c10::irange(1, iter.ndim())) {
      if (dst_strides[dim] % kUint8CopyWordBytes != 0 ||
          src_strides[dim] % kUint8CopyWordBytes != 0) {
        return false;
      }
    }
  }
  if (!iter.tensor_base(0).is_non_overlapping_and_dense() ||
      !iter.tensor_base(1).is_non_overlapping_and_dense() ||
      iter.tensor_base(0).is_alias_of(iter.tensor_base(1))) {
    return false;
  }
  auto* dst = iter.data_ptr(0);
  const auto* src = iter.data_ptr(1);
  if (reinterpret_cast<std::uintptr_t>(dst) % kUint8CopyWordBytes != 0 ||
      reinterpret_cast<std::uintptr_t>(src) % kUint8CopyWordBytes != 0) {
    return false;
  }
  const auto* prop = at::cuda::getCurrentDeviceProperties();
  if (prop->major != 9 || prop->minor != 0) {
    return false;
  }
  const auto stream = at::cuda::getCurrentCUDAStream();
  if (tiled_reorder) {
    const auto a_extent = static_cast<uint32_t>(shape[4]);
    const auto b_extent = static_cast<uint32_t>(shape[3]);
    const auto blocks = (a_extent / kUint8ReorderTilesPerBlock) * b_extent;
    ppu_uint8_copy_tiled_reorder_kernel<<<blocks, kUint8CopyThreads, 0, stream>>>(
        static_cast<const uint32_t*>(src), static_cast<uint32_t*>(dst), a_extent, b_extent);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return true;
  }

  DimVector packed_shape(shape.begin(), shape.end());
  DimVector packed_dst_strides(dst_strides.begin(), dst_strides.end());
  DimVector packed_src_strides(src_strides.begin(), src_strides.end());
  packed_shape[0] /= kUint8CopyWordBytes;
  packed_dst_strides[0] = packed_src_strides[0] = kUint8CopyWordBytes;
  const int first_dim = packed_shape[0] == 1 ? 1 : 0;
  const int64_t* strides[] = {
      packed_dst_strides.data() + first_dim,
      packed_src_strides.data() + first_dim};
  const int64_t word_sizes[] = {kUint8CopyWordBytes, kUint8CopyWordBytes};
  const OffsetCalculator<2> offsets(
      iter.ndim() - first_dim, packed_shape.data() + first_dim, strides, word_sizes);
  const auto words = static_cast<uint32_t>(iter.numel() / kUint8CopyWordBytes);
  const auto blocks = (words + kUint8CopyWordsPerBlock - 1) / kUint8CopyWordsPerBlock;
  ppu_uint8_copy_vec4_kernel<<<blocks, kUint8CopyThreads, 0, stream>>>(
      static_cast<uint32_t*>(dst), static_cast<const uint32_t*>(src), words, offsets);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return true;
}

bool try_ppu_fp32_to_bf16_striped(TensorIteratorBase& iter) {
  const auto numel = iter.numel();
  if (!ppu_copy_opt_enabled() || numel < kBf16CopyMinElements ||
      !iter.is_contiguous() || iter.device(0) != iter.device(1)) {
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
  constexpr int64_t max_chunk_elements =
      (std::numeric_limits<int32_t>::max() - 1) / sizeof(float) + 1;
  static_assert(max_chunk_elements % kBf16CopyBlockElements == 0);
  int64_t chunk_elements = numel;
  if (chunk_elements > max_chunk_elements) {
    do {
      chunk_elements = 1 + (chunk_elements - 1) / 2;
    } while (chunk_elements > max_chunk_elements);
    // Keep every chunk start aligned and leave a partial block only at the end.
    chunk_elements = ((chunk_elements + kBf16CopyBlockElements - 1) /
        kBf16CopyBlockElements) * kBf16CopyBlockElements;
  }
  const auto stream = at::cuda::getCurrentCUDAStream();
  for (int64_t offset = 0; offset < numel;) {
    const auto count = std::min(chunk_elements, numel - offset);
    const auto blocks = (count + kBf16CopyBlockElements - 1) / kBf16CopyBlockElements;
    ppu_fp32_to_bf16_striped_kernel<<<blocks, kBf16CopyThreads, 0, stream>>>(
        src + offset, dst + offset, static_cast<uint32_t>(count));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    offset += count;
  }
  return true;
}

} // namespace at::native
