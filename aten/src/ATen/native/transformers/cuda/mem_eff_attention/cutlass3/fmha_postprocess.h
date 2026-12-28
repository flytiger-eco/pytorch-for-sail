// Backward epilogue helper: store an MMA accumulator tile (dQ or dK/dV) to
// global memory, applying an optional scale and row/col bounds checks.
#pragma once

#include <cuda_runtime.h>

#include <cute/tensor.hpp>
#include <cutlass/numeric_types.h>

#include "fmha_utils.h"

namespace mem_eff_cutlass3 {

using namespace cute;

template <typename Element, int kBlockRows, int kCols, typename AccTensor, typename TiledMma>
CUTLASS_DEVICE void fmha_bwd_epilogue_store(
    AccTensor& acc, int thread_idx, TiledMma tiled_mma,
    Element* g_base, int64_t stride_m,
    int row_base, int seqlen_rows, int head_dim, float scale) {
#if defined(__HGGC_ARCH__) && (__HGGC_ARCH__ == 100 || __HGGC_ARCH__ == 150 || __HGGC_ARCH__ == 170)
  auto thr_mma = tiled_mma.get_thread_slice(thread_idx);
  Tensor cAcc = thr_mma.partition_C(
      make_identity_tensor(Shape<Int<kBlockRows>, Int<kCols>>{}));
  Tensor cAcc_rowcol = make_tensor(
      cAcc.data(), convert_layout_acc_rowcol(cAcc.layout()));
  Tensor acc_rowcol = make_tensor(
      acc.data(), convert_layout_acc_rowcol(acc.layout()));
  static_assert(CUTE_STATIC_V(size<0>(cAcc_rowcol)) == CUTE_STATIC_V(size<0>(acc_rowcol)));
  static_assert(CUTE_STATIC_V(size<1>(cAcc_rowcol)) == CUTE_STATIC_V(size<1>(acc_rowcol)));

  #pragma unroll
  for (int mi = 0; mi < size<0>(acc_rowcol); ++mi) {
    int const row = row_base + int(get<0>(cAcc_rowcol(mi, _0{})));
    if (row < seqlen_rows) {
      #pragma unroll
      for (int ni = 0; ni < size<1>(acc_rowcol); ++ni) {
        int const col = int(get<1>(cAcc_rowcol(mi, ni)));
        if (col < head_dim) {
          g_base[int64_t(row) * stride_m + col] =
              Element(acc_rowcol(mi, ni) * scale);
        }
      }
    }
  }
#else
  (void)acc; (void)thread_idx; (void)tiled_mma; (void)g_base; (void)stride_m;
  (void)row_base; (void)seqlen_rows; (void)head_dim; (void)scale;
#endif
}

}  // namespace mem_eff_cutlass3
