#pragma once

#if defined(USE_PPU)

#include <ATen/core/IListRef_inl.h>
#include <cstdint>

namespace at::native::ppu_cat_opt {

// Fast path for aten::cat along the last dimension with row-contiguous
// (possibly strided / broadcast) inputs. Returns false when ineligible so
// the caller keeps the original implementation.
bool try_launch_cat_opt(
    const MaterializedITensorListRef& tensors,
    int64_t dim,
    const Tensor& out);

}

#endif