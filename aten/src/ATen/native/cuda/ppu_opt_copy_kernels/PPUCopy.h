#pragma once

namespace at {
struct TensorIteratorBase;

namespace native {
bool try_ppu_fp32_to_bf16_striped(TensorIteratorBase& iter);
} // namespace native
} // namespace at
