// Mask application for the PPU0010 fwd kernel. Adapted from
// flex-flash-attention hopper/mask.h (non-PackGQA, non-SwapAB path).
#pragma once

#include <cute/tensor.hpp>

#include "fmha_utils.h"

namespace mem_eff_cutlass3 {

using namespace cute;

template <int kBlockM, int kBlockN, typename TiledMma>
struct FmhaMask {
  int const thread_idx;
  int const seqlen_q, seqlen_k;
  int const custom_mask_type;

  CUTLASS_DEVICE
    FmhaMask(const int thread_idx, const int seqlen_q, const int seqlen_k, const int custom_mask_type)
      : thread_idx(thread_idx),
        seqlen_q(seqlen_q),
        seqlen_k(seqlen_k),
        custom_mask_type(custom_mask_type) {}

  template <bool Seqlenk_mask = false, bool Causal_mask = false, typename Engine, typename Layout>
  CUTLASS_DEVICE void apply(Tensor<Engine, Layout>& tSrS, const int m_block, const int n_block) const {
    static_assert(Layout::rank == 3, "Only support 3D Tensor");
    if constexpr (!Seqlenk_mask && !Causal_mask) {
      return;
    }
    auto thread_mma = TiledMma{}.get_thread_slice(thread_idx);
    auto thread0_mma = TiledMma{}.get_thread_slice(_0{});

    Tensor cS = cute::make_identity_tensor(Shape<Int<kBlockM>, Int<kBlockN>>{});
    Tensor tScS = thread_mma.partition_C(cS);
    Tensor tSrS_rowcol = make_tensor(tSrS.data(), convert_layout_acc_rowcol(tSrS.layout()));
    Tensor tScS_rowcol = make_tensor(tScS.data(), convert_layout_acc_rowcol(tScS.layout()));
    Tensor t0ScS = thread0_mma.partition_C(cS);
    Tensor t0ScS_rowcol = make_tensor(t0ScS.data(), convert_layout_acc_rowcol(t0ScS.layout()));

    int const thread_col_offset = get<1>(tScS_rowcol(_0{}, _0{}));
    int const seqlenk_col_limit = seqlen_k - n_block * kBlockN - thread_col_offset;
    if constexpr (!Causal_mask) {
      if constexpr (Seqlenk_mask) {
        #pragma unroll
        for (int n = 0; n < size<1>(tSrS_rowcol); ++n) {
          if (int(get<1>(t0ScS_rowcol(_0{}, n))) >= seqlenk_col_limit) {
            #pragma unroll
            for (int m = 0; m < size<0>(tSrS_rowcol); ++m) {
              tSrS_rowcol(m, n) = -INFINITY;
            }
          }
        }
      }
    } else {
      // BottomRight (custom_mask_type == 2): j <= i + seqlen_k - seqlen_q.
      // TopLeft    (custom_mask_type == 1): j <= i.
      int const causal_row_offset =
          1 - n_block * kBlockN - thread_col_offset +
          (custom_mask_type == 2 ? seqlen_k - seqlen_q : 0);
      #pragma unroll
      for (int m = 0; m < size<0>(tSrS_rowcol); ++m) {
        int const row_idx = int(get<0>(tScS_rowcol(m, _0{}))) + m_block * kBlockM;
        int const col_limit_right = !Seqlenk_mask
            ? row_idx + causal_row_offset
            : __viaddmin_s32(row_idx, causal_row_offset, seqlenk_col_limit);
        #pragma unroll
        for (int n = 0; n < size<1>(tSrS_rowcol); ++n) {
          if (int(get<1>(t0ScS_rowcol(_0{}, n))) >= col_limit_right) {
            tSrS_rowcol(m, n) = -INFINITY;
          }
        }
      }
    }
  }
};

}  // namespace mem_eff_cutlass3
