#pragma once

// PPU0015 (sm8.9) ACTLIZE C++ fast path for aten::_grouped_mm (bf16, 2d x 3d).
// Device code is compiled by hgcc (see aten/src/ATen/CMakeLists.txt, USE_PPU
// block); this header is the host-side entry consumed by GroupedBlas.cpp.

#include <ATen/core/Tensor.h>

namespace at::native::ppu_grouped_mm {

// Returns true when the fast path handled the call (out is filled).
// Returns false when admission fails; the caller must use the native routing.
// `out` must be the tensor from create_grouped_gemm_output_tensor (padded ld).
bool try_grouped_mm_bf16(
    const Tensor& mat_a,
    const Tensor& mat_b,
    const Tensor& offs,
    Tensor& out);

} // namespace at::native::ppu_grouped_mm