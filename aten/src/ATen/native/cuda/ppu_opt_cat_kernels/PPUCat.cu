#define TORCH_ASSERT_ONLY_METHOD_OPERATORS
#include <ATen/native/cuda/ppu_opt_cat_kernels/PPUCat.h>

#if defined(USE_PPU)

#include <ATen/core/Tensor.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/native/Resize.h>
#include <ATen/native/cuda/MemoryAccess.cuh>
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
// Metadata layout (int64): [n_leading, sizes[kMaxLeadingDims],
// then per input: ptr, col_offset, width, strides[kMaxLeadingDims]].
constexpr int kHeaderFields = 1 + kMaxLeadingDims;
constexpr int kInputFields = 3 + kMaxLeadingDims;

// Each thread copies one 16-byte vector, addressed by a flat per-input
// vector index. Rows may be strided or broadcast (stride 0): the row offset
// is reconstructed from the leading-dim sizes and per-input strides.
template <typename T>
__global__ void ppu_cat_row_vector_kernel(
    const int64_t* __restrict__ metadata,
    T* __restrict__ output,
    int64_t out_width,
    int64_t rows) {
  constexpr int kVec = 16 / sizeof(T);
  const int64_t input_idx = blockIdx.y;
  const int64_t n_leading = metadata[0];
  const int64_t* sizes = metadata + 1;
  const int64_t* info = metadata + kHeaderFields + input_idx * kInputFields;
  const auto* input = reinterpret_cast<const T*>(info[0]);
  const int64_t col_offset = info[1];
  const int64_t width = info[2];
  const int64_t* strides = info + 3;

  const int64_t vectors_per_row = width / kVec;
  const int64_t flat = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (flat >= rows * vectors_per_row) {
    return;
  }
  const int64_t row = flat / vectors_per_row;
  const int64_t vec = flat % vectors_per_row;

  // Decompose the linear row index into leading-dim indices.
  int64_t rem = row;
  int64_t src_offset = 0;
  for (int64_t d = n_leading - 1; d >= 0; --d) {
    const int64_t size = sizes[d];
    const int64_t idx = rem % size;
    rem /= size;
    src_offset += idx * strides[d];
  }

  using Vector = memory::aligned_vector<T, kVec>;
  const Vector value = *reinterpret_cast<const Vector*>(input + src_offset + vec * kVec);
  *reinterpret_cast<Vector*>(output + row * out_width + col_offset + vec * kVec) = value;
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
  const auto* prop = at::cuda::getCurrentDeviceProperties();
  if (!((prop->major == 8 && prop->minor == 9) ||
        (prop->major == 9 && prop->minor == 0))) {
    return false;
  }
  const auto dtype = out.scalar_type();
  if (dtype != at::kBFloat16 && dtype != at::kHalf && dtype != at::kFloat) {
    return false;
  }
  const int64_t nDims = out.dim();
  // Only the last-dim concat with row-contiguous inputs is handled.
  if (dim != nDims - 1 || nDims - 1 > kMaxLeadingDims) {
    return false;
  }
  const int64_t n_leading = nDims - 1;
  int64_t rows = 1;
  for (int64_t d = 0; d < n_leading; ++d) {
    rows *= out.size(d);
  }
  const int64_t out_width = out.size(nDims - 1);
  const int64_t elem_size = out.element_size();
  const int64_t vec = 16 / elem_size;
  if (out_width % vec != 0 ||
      reinterpret_cast<std::uintptr_t>(out.const_data_ptr()) % 16 != 0) {
    return false;
  }
  // No minimum-size gate: an ON/OFF sweep (numel 192 .. 151M, strided and
  // stride-0 broadcast inputs) shows the fast path wins at every size; the
  // pinned-metadata + H2D setup adds only ~1us over the native launch floor.

  std::vector<int64_t> metadata;
  metadata.reserve(kHeaderFields + tensors.size() * kInputFields);
  metadata.push_back(n_leading);
  for (int64_t d = 0; d < kMaxLeadingDims; ++d) {
    metadata.push_back(d < n_leading ? out.size(d) : 1);
  }
  int64_t col_offset = 0;
  int64_t max_vectors = 0;
  int64_t n_nonempty = 0;
  bool any_noncontiguous = false;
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
    any_noncontiguous |= !tensor.is_contiguous();
    // Row-contiguous: last-dim stride 1, every row start 16B-aligned.
    if (tensor.stride(nDims - 1) != 1 || width % vec != 0 ||
        reinterpret_cast<std::uintptr_t>(tensor.const_data_ptr()) % 16 != 0) {
      return false;
    }
    for (int64_t d = 0; d < n_leading; ++d) {
      if (tensor.size(d) > 1 && tensor.stride(d) % vec != 0) {
        return false;
      }
    }
    if (col_offset > std::numeric_limits<int64_t>::max() - width) {
      return false;
    }
    metadata.push_back(reinterpret_cast<int64_t>(tensor.const_data_ptr()));
    metadata.push_back(col_offset);
    metadata.push_back(width);
    for (int64_t d = 0; d < kMaxLeadingDims; ++d) {
      metadata.push_back(d < n_leading ? tensor.stride(d) : 0);
    }
    col_offset += width;
    max_vectors = std::max(max_vectors, rows * (width / vec));
    ++n_nonempty;
  }
  if (col_offset != out_width || max_vectors == 0 || !any_noncontiguous) {
    // Fully contiguous inputs already hit the native vectorized path.
    return false;
  }
  const int64_t num_blocks = (max_vectors + kThreads - 1) / kThreads;
  if (num_blocks > prop->maxGridSize[0] ||
      n_nonempty > prop->maxGridSize[1]) {
    return false;
  }

  auto packed_cpu = at::empty(
      {static_cast<int64_t>(metadata.size())},
      at::TensorOptions().dtype(at::kLong).pinned_memory(true));
  std::memcpy(packed_cpu.mutable_data_ptr<int64_t>(), metadata.data(),
              metadata.size() * sizeof(int64_t));
  auto packed = packed_cpu.to(out.device(), /*non_blocking=*/true);
  const auto* device_metadata = packed.const_data_ptr<int64_t>();
  const dim3 grid(static_cast<unsigned>(num_blocks),
                  static_cast<unsigned>(n_nonempty));
  const auto stream = at::cuda::getCurrentCUDAStream(out.get_device());
  auto* output = out.mutable_data_ptr();
  if (dtype == at::kBFloat16) {
    ppu_cat_row_vector_kernel<BFloat16><<<grid, kThreads, 0, stream>>>(
        device_metadata, reinterpret_cast<BFloat16*>(output), out_width, rows);
  } else if (dtype == at::kHalf) {
    ppu_cat_row_vector_kernel<Half><<<grid, kThreads, 0, stream>>>(
        device_metadata, reinterpret_cast<Half*>(output), out_width, rows);
  } else {
    ppu_cat_row_vector_kernel<float><<<grid, kThreads, 0, stream>>>(
        device_metadata, reinterpret_cast<float*>(output), out_width, rows);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return true;
}

}

#endif