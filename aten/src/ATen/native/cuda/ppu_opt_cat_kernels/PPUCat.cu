#define TORCH_ASSERT_ONLY_METHOD_OPERATORS
#include <ATen/native/cuda/ppu_opt_cat_kernels/PPUCat.h>

#if defined(USE_PPU)

#include <ATen/core/Tensor.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDAGraphsUtils.cuh>
#include <ATen/native/Resize.h>
#include <c10/cuda/CUDAAllocatorConfig.h>
#include <c10/cuda/CUDAException.h>
#include <c10/util/env.h>

#ifndef AT_PER_OPERATOR_HEADERS
#include <ATen/Functions.h>
#else
#include <ATen/ops/empty.h>
#endif

#include <algorithm>
#include <cstring>
#include <limits>
#include <vector>

namespace at::native::ppu_cat_opt {

constexpr int kThreads = 128;
constexpr int kMaxLeadingDims = 8;
constexpr int kVecBytes = 16;
// Per input: ptr, column offset, width, leading byte strides, row divisor, row byte stride.
constexpr int kHeaderFields = 1 + kMaxLeadingDims;
constexpr int kSimpleRowFields = 3 + kMaxLeadingDims;
constexpr int kInputFields = kSimpleRowFields + 2;

struct alignas(16) Vec16 {
  char data[kVecBytes];
};

// Decompose the linear row index into leading-dim indices and reconstruct
// the byte offset. Handles strided slices and stride-0 broadcast views.
__device__ __forceinline__ int64_t cat_row_offset(
    const int64_t* __restrict__ sizes,
    const int64_t* __restrict__ strides,
    int64_t n_leading,
    int64_t row) {
  int64_t rem = row;
  int64_t off = 0;
  for (int64_t d = n_leading - 1; d >= 0; --d) {
    const int64_t size = sizes[d];
    const int64_t idx = rem % size;
    rem /= size;
    off += idx * strides[d];
  }
  return off;
}

// Fast kernel: host guarantees every row start and width is 16B aligned.
// Each thread copies one 16-byte vector addressed by a flat per-input index.
__global__ void ppu_cat_row_vector_kernel(
    const int64_t* __restrict__ metadata,
    char* __restrict__ output,
    int64_t out_width_bytes,
    int64_t rows) {
  const int64_t input_idx = blockIdx.y;
  const int64_t n_leading = metadata[0];
  const int64_t* sizes = metadata + 1;
  const int64_t* info = metadata + kHeaderFields + input_idx * kInputFields;
  const auto* input = reinterpret_cast<const char*>(info[0]);
  const int64_t col_offset = info[1];
  const int64_t width_bytes = info[2];
  const int64_t* strides = info + 3;

  const int64_t vectors_per_row = width_bytes / kVecBytes;
  const int64_t flat = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (flat >= rows * vectors_per_row) {
    return;
  }
  const int64_t row = flat / vectors_per_row;
  const int64_t vec = flat % vectors_per_row;
  const int64_t src_offset = cat_row_offset(sizes, strides, n_leading, row);
  const Vec16 value =
      *reinterpret_cast<const Vec16*>(input + src_offset + vec * kVecBytes);
  *reinterpret_cast<Vec16*>(
      output + row * out_width_bytes + col_offset + vec * kVecBytes) = value;
}

__device__ __forceinline__ void cat_row_vector_folded_index_copy(
    const int64_t* __restrict__ metadata,
    char* __restrict__ output,
    int64_t out_width_bytes,
    uint32_t rows,
    uint32_t input_idx,
    uint32_t input_block) {
  const int64_t* info = metadata + kHeaderFields + input_idx * kInputFields;
  const auto* input = reinterpret_cast<const char*>(info[0]);
  const auto vectors_per_row = static_cast<uint32_t>(info[2] / kVecBytes);
  const uint32_t flat = input_block * blockDim.x + threadIdx.x;
  if (flat >= rows * vectors_per_row) {
    return;
  }
  const uint32_t row = flat / vectors_per_row;
  const uint32_t vec = flat - row * vectors_per_row;
  const auto divisor = static_cast<uint32_t>(info[kSimpleRowFields]);
  const uint32_t src_row = divisor == 1 ? row : row / divisor;
  const int64_t src_offset =
      static_cast<int64_t>(src_row) * info[kSimpleRowFields + 1];
  const int64_t vec_offset = static_cast<int64_t>(vec) * kVecBytes;
  const Vec16 value =
      *reinterpret_cast<const Vec16*>(input + src_offset + vec_offset);
  *reinterpret_cast<Vec16*>(
      output + row * out_width_bytes + info[1] + vec_offset) = value;
}

__global__ void ppu_cat_row_vector_folded_index_kernel(
    const int64_t* __restrict__ metadata,
    char* __restrict__ output,
    int64_t out_width_bytes,
    uint32_t rows) {
  cat_row_vector_folded_index_copy(
      metadata, output, out_width_bytes, rows, blockIdx.y, blockIdx.x);
}

__global__ void ppu_cat_row_vector_folded_index_compact_kernel(
    const int64_t* __restrict__ metadata,
    char* __restrict__ output,
    int64_t out_width_bytes,
    uint32_t rows,
    uint32_t first_input_blocks) {
  const uint32_t input_idx = blockIdx.x >= first_input_blocks;
  const uint32_t input_block = blockIdx.x - input_idx * first_input_blocks;
  cat_row_vector_folded_index_copy(
      metadata, output, out_width_bytes, rows, input_idx, input_block);
}

// Generic kernel: misaligned row starts and non-vector-multiple widths.
// Each thread copies one 16-byte chunk; full chunks with aligned src/dst
// use vector access, everything else falls back to a byte loop.
__global__ void ppu_cat_row_generic_kernel(
    const int64_t* __restrict__ metadata,
    char* __restrict__ output,
    int64_t out_width_bytes,
    int64_t rows) {
  const int64_t input_idx = blockIdx.y;
  const int64_t n_leading = metadata[0];
  const int64_t* sizes = metadata + 1;
  const int64_t* info = metadata + kHeaderFields + input_idx * kInputFields;
  const auto* input = reinterpret_cast<const char*>(info[0]);
  const int64_t col_offset = info[1];
  const int64_t width_bytes = info[2];
  const int64_t* strides = info + 3;

  const int64_t chunks_per_row = (width_bytes + kVecBytes - 1) / kVecBytes;
  const int64_t flat = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (flat >= rows * chunks_per_row) {
    return;
  }
  const int64_t row = flat / chunks_per_row;
  const int64_t chunk = flat % chunks_per_row;
  const int64_t src_offset = cat_row_offset(sizes, strides, n_leading, row);
  const char* src = input + src_offset + chunk * kVecBytes;
  char* dst = output + row * out_width_bytes + col_offset + chunk * kVecBytes;
  const int64_t nbytes = std::min<int64_t>(kVecBytes, width_bytes - chunk * kVecBytes);
  if (nbytes == kVecBytes &&
      reinterpret_cast<std::uintptr_t>(src) % kVecBytes == 0 &&
      reinterpret_cast<std::uintptr_t>(dst) % kVecBytes == 0) {
    *reinterpret_cast<Vec16*>(dst) = *reinterpret_cast<const Vec16*>(src);
  } else {
    for (int64_t i = 0; i < nbytes; ++i) {
      dst[i] = src[i];
    }
  }
}

// Whitelist mirroring the native fallback's dtype support: Shape.cu's
// non-contiguous cat dispatch covers AT_ALL_TYPES_AND_COMPLEX plus
// kComplexHalf/kHalf/kBool/kBFloat16, the four float8 variants (NOT
// Float8_e8m0fnu), AT_BAREBONES_UNSIGNED_TYPES (UInt16/32/64 only) and
// kFloat4_e2m1fn_x2, with bits types handled by AT_DISPATCH_BIT_TYPES.
// A whitelist (not a blacklist) keeps shell dtypes absent from that
// dispatch (e.g. UInt1..UInt7, Float8_e8m0fnu) raising here exactly as
// they do with the opt disabled.
bool cat_dtype_supported_by_native(at::ScalarType t) {
  if (c10::isBitsType(t)) {
    return true;
  }
  switch (t) {
    case at::kByte:
    case at::kChar:
    case at::kShort:
    case at::kInt:
    case at::kLong:
    case at::kHalf:
    case at::kFloat:
    case at::kDouble:
    case at::kBool:
    case at::kBFloat16:
    case at::kComplexHalf:
    case at::kComplexFloat:
    case at::kComplexDouble:
    case at::kFloat8_e4m3fn:
    case at::kFloat8_e4m3fnuz:
    case at::kFloat8_e5m2:
    case at::kFloat8_e5m2fnuz:
    case at::kUInt16:
    case at::kUInt32:
    case at::kUInt64:
    case at::kFloat4_e2m1fn_x2:
      return true;
    default:
      return false;
  }
}

struct SimpleRow {
  int64_t divisor;
  int64_t stride;
};

static SimpleRow simplify_cat_row(const Tensor& tensor, int64_t n_leading) {
  int64_t divisor = 1;
  int64_t stride = 0;
  int64_t distinct_rows = 1;
  // An inner broadcast suffix divides the row index before the linear step.
  for (int64_t d = n_leading - 1; d >= 0; --d) {
    const int64_t size = tensor.size(d);
    if (size == 1) {
      continue;
    }
    const int64_t dim_stride = tensor.stride(d);
    if (stride == 0) {
      if (dim_stride == 0) {
        divisor *= size;
        continue;
      }
      stride = dim_stride;
    } else if (stride > std::numeric_limits<int64_t>::max() / distinct_rows ||
               dim_stride != stride * distinct_rows) {
      return {0, 0};
    }
    distinct_rows *= size;
  }
  return {stride == 0 ? 1 : divisor, stride};
}

bool try_launch_cat_opt(
    const MaterializedITensorListRef& tensors,
    int64_t dim,
    const Tensor& out) {
  static const bool enabled =
      !c10::utils::check_env("PYTORCH_DISABLE_PPU_CAT_OPT").value_or(false);
  if (!enabled || tensors.size() < 2 || out.numel() == 0 ||
      out.layout() != at::kStrided || !out.is_cuda() ||
      !out.is_contiguous() || out.is_neg() || out.is_conj()) {
    return false;
  }
  // Cheap host-side rejections first, so native paths (non-last-dim or
  // fully contiguous cats) never pay for device/capture runtime queries.
  const int64_t nDims = out.dim();
  // Only the last-dim concat with row-contiguous inputs is handled.
  if (dim != nDims - 1 || nDims - 1 > kMaxLeadingDims) {
    return false;
  }
  // Fully contiguous inputs already hit the faster native vectorized path;
  // bail out before any metadata work to keep that path overhead-free.
  bool all_contiguous = true;
  for (const auto& ref : tensors) {
    if (!ref.get().is_contiguous()) {
      all_contiguous = false;
      break;
    }
  }
  if (all_contiguous) {
    return false;
  }
  // The host-register allocator can leak its buffer if registration fails.
  if (c10::cuda::CUDACachingAllocator::CUDAAllocatorConfig::
          pinned_use_cuda_host_register()) {
    return false;
  }
  const auto* prop = at::cuda::getCurrentDeviceProperties();
  if (!((prop->major == 8 && prop->minor == 9) ||
        (prop->major == 9 && prop->minor == 0))) {
    return false;
  }
  // Pinned metadata freed during graph capture is never recycled by the
  // caching host allocator, so repeated captures would leak pinned memory.
  if (at::cuda::currentStreamCaptureStatus() != at::cuda::CaptureStatus::None) {
    return false;
  }
  // Pure byte copy, but dtype support must stay identical to the native
  // fallback so toggling the opt never changes which cats succeed.
  const auto dtype = out.scalar_type();
  if (!cat_dtype_supported_by_native(dtype)) {
    return false;
  }
  const int64_t elem_size = out.element_size();
  const int64_t n_leading = nDims - 1;
  int64_t rows = 1;
  for (int64_t d = 0; d < n_leading; ++d) {
    rows *= out.size(d);
  }
  const int64_t out_width = out.size(nDims - 1);
  if (out_width > std::numeric_limits<int64_t>::max() / elem_size) {
    return false;
  }
  const int64_t out_width_bytes = out_width * elem_size;
  // No minimum-size gate: an ON/OFF sweep (numel 192 .. 151M, strided and
  // stride-0 broadcast inputs) shows the fast path wins at every size; the
  // pinned-metadata + H2D setup adds only ~1us over the native launch floor.
  bool all_aligned =
      out_width_bytes % kVecBytes == 0 &&
      reinterpret_cast<std::uintptr_t>(out.const_data_ptr()) % kVecBytes == 0;

  std::vector<int64_t> metadata;
  metadata.reserve(kHeaderFields + tensors.size() * kInputFields);
  metadata.push_back(n_leading);
  for (int64_t d = 0; d < kMaxLeadingDims; ++d) {
    metadata.push_back(d < n_leading ? out.size(d) : 1);
  }
  int64_t col_offset = 0;
  int64_t max_chunks = 0;
  int64_t max_chunks_per_row = 0;
  int64_t first_chunks_per_row = 0;
  int64_t sum_chunks_per_row = 0;
  int64_t n_nonempty = 0;
  bool all_simple_rows = true;
  for (const auto& ref : tensors) {
    const auto& tensor = ref.get();
    if (tensor.scalar_type() != dtype || tensor.layout() != at::kStrided ||
        tensor.device() != out.device() || tensor.dim() != nDims ||
        tensor.is_neg() || tensor.is_conj() ||
        out.storage().is_alias_of(tensor.storage())) {
      return false;
    }
    for (int64_t d = 0; d < n_leading; ++d) {
      if (tensor.size(d) != out.size(d)) {
        return false;
      }
    }
    const int64_t width = tensor.size(nDims - 1);
    if (width == 0) {
      continue;
    }
    // Row-contiguous in elements; byte alignment is handled by kernel choice.
    if (tensor.stride(nDims - 1) != 1 ||
        width > std::numeric_limits<int64_t>::max() / elem_size) {
      return false;
    }
    const int64_t width_bytes = width * elem_size;
    all_aligned &= width_bytes % kVecBytes == 0 &&
        reinterpret_cast<std::uintptr_t>(tensor.const_data_ptr()) % kVecBytes == 0;
    for (int64_t d = 0; d < n_leading; ++d) {
      const int64_t stride = tensor.stride(d);
      if (stride > std::numeric_limits<int64_t>::max() / elem_size) {
        return false;
      }
      if (tensor.size(d) > 1 && (stride * elem_size) % kVecBytes != 0) {
        all_aligned = false;
      }
    }
    if (col_offset > std::numeric_limits<int64_t>::max() - width_bytes) {
      return false;
    }
    metadata.push_back(reinterpret_cast<int64_t>(tensor.const_data_ptr()));
    metadata.push_back(col_offset);
    metadata.push_back(width_bytes);
    for (int64_t d = 0; d < kMaxLeadingDims; ++d) {
      metadata.push_back(d < n_leading ? tensor.stride(d) * elem_size : 0);
    }
    const SimpleRow simple = all_aligned && all_simple_rows
        ? simplify_cat_row(tensor, n_leading)
        : SimpleRow{0, 0};
    all_simple_rows &= simple.divisor != 0;
    metadata.push_back(simple.divisor);
    metadata.push_back(simple.stride * elem_size);
    col_offset += width_bytes;
    const int64_t chunks_per_row = (width_bytes + kVecBytes - 1) / kVecBytes;
    max_chunks = std::max(max_chunks, rows * chunks_per_row);
    max_chunks_per_row = std::max(max_chunks_per_row, chunks_per_row);
    if (n_nonempty == 0) {
      first_chunks_per_row = chunks_per_row;
    }
    sum_chunks_per_row += chunks_per_row;
    ++n_nonempty;
  }
  if (col_offset != out_width_bytes || max_chunks == 0) {
    return false;
  }
  // grid.x is sized by the widest input, so narrow inputs launch mostly-idle
  // blocks. Gate on the useful fraction of scheduled slots: a max/min width
  // ratio alone misses "one wide + many narrow" lists (ratio exactly at the
  // limit while ~95% of blocks do no copy). Keep the native fallback below a
  // quarter utilization.
  if (sum_chunks_per_row * 4 < n_nonempty * max_chunks_per_row) {
    return false;
  }
  const int64_t num_blocks = (max_chunks + kThreads - 1) / kThreads;
  if (num_blocks > prop->maxGridSize[0] ||
      n_nonempty > prop->maxGridSize[1]) {
    return false;
  }

  const bool folded_index =
      all_simple_rows && max_chunks <= std::numeric_limits<uint32_t>::max();
  int64_t first_input_blocks = 0;
  int64_t compact_blocks = 0;
  if (folded_index && n_nonempty == 2 &&
      sum_chunks_per_row < 2 * max_chunks_per_row) {
    first_input_blocks = (rows * first_chunks_per_row + kThreads - 1) / kThreads;
    const int64_t second_input_blocks =
        (rows * (sum_chunks_per_row - first_chunks_per_row) + kThreads - 1) /
        kThreads;
    const int64_t total_input_blocks = first_input_blocks + second_input_blocks;
    if (first_input_blocks != second_input_blocks &&
        total_input_blocks <= prop->maxGridSize[0]) {
      compact_blocks = total_input_blocks;
    }
  }

  // Metadata allocations are best-effort: if they fail (e.g. device OOM with
  // preallocated inputs/out), fall back to the native path, which needs no
  // extra allocation.
  Tensor packed;
  try {
    at::Tensor packed_cpu;
    try {
      packed_cpu = at::empty(
          {static_cast<int64_t>(metadata.size())},
          at::TensorOptions().dtype(at::kLong).pinned_memory(true));
    } catch (const c10::AcceleratorError& e) {
      // The pinned allocator reports cudaHostAlloc failures through
      // C10_CUDA_CHECK (AcceleratorError), not OutOfMemoryError. Fall back
      // only on allocation failure; other CUDA errors must propagate.
      if (e.get_error_code() != cudaErrorMemoryAllocation) {
        throw;
      }
      return false;
    }
    std::memcpy(packed_cpu.mutable_data_ptr<int64_t>(), metadata.data(),
                metadata.size() * sizeof(int64_t));
    packed = packed_cpu.to(out.device(), /*non_blocking=*/true);
  } catch (const c10::OutOfMemoryError&) {
    return false;
  }
  const auto* device_metadata = packed.const_data_ptr<int64_t>();
  const dim3 grid(static_cast<unsigned>(num_blocks),
                  static_cast<unsigned>(n_nonempty));
  const auto stream = at::cuda::getCurrentCUDAStream(out.get_device());
  auto* output = reinterpret_cast<char*>(out.mutable_data_ptr());
  if (compact_blocks != 0) {
    ppu_cat_row_vector_folded_index_compact_kernel<<<
        static_cast<unsigned>(compact_blocks), kThreads, 0, stream>>>(
        device_metadata,
        output,
        out_width_bytes,
        static_cast<uint32_t>(rows),
        static_cast<uint32_t>(first_input_blocks));
  } else if (folded_index) {
    ppu_cat_row_vector_folded_index_kernel<<<grid, kThreads, 0, stream>>>(
        device_metadata, output, out_width_bytes, static_cast<uint32_t>(rows));
  } else if (all_aligned) {
    ppu_cat_row_vector_kernel<<<grid, kThreads, 0, stream>>>(
        device_metadata, output, out_width_bytes, rows);
  } else {
    ppu_cat_row_generic_kernel<<<grid, kThreads, 0, stream>>>(
        device_metadata, output, out_width_bytes, rows);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return true;
}

}

#endif