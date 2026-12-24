// Backward preprocess kernel: delta[b, h, row] = sum_d do * out.
#pragma once

#include <cuda_runtime.h>

#include <cute/tensor.hpp>
#include <cutlass/numeric_types.h>

#include "fmha_api.h"
#include "fmha_utils.h"

namespace mem_eff_cutlass3 {

using namespace cute;

template <typename Traits>
CUTLASS_DEVICE void fmha_bwd_preprocess_device(FmhaBwdParams const& params) {
#if defined(__HGGC_ARCH__) && (__HGGC_ARCH__ == 100 || __HGGC_ARCH__ == 150 || __HGGC_ARCH__ == 170)
  using Element = typename Traits::Element;
  static constexpr int kHeadDimV = Traits::kHeadDimV;
  static constexpr int kBlockRows = 128;

  int const thread_idx = threadIdx.x;
  int const row = blockIdx.x * kBlockRows + thread_idx;
  int const bidh = blockIdx.y;
  int const bidb = blockIdx.z;

  if (row >= params.seqlen_q) {
    return;
  }

  bool const is_varlen = params.cu_seqlens_q != nullptr;
  int q_start = 0;
  int seqlen_q = params.seqlen_q;
  if (is_varlen) {
    q_start = params.cu_seqlens_q[bidb];
    seqlen_q = params.cu_seqlens_q[bidb + 1] - q_start;
  }

  // Rows beyond this batch's query length are never read by the mainloop;
  // zero them so no uninitialized / NaN values can propagate.
  float* delta_base = params.delta_ptr +
      int64_t(bidb) * params.delta_strideB +
      int64_t(bidh) * params.delta_strideH;
  if (row >= seqlen_q) {
    delta_base[row] = 0.f;
    return;
  }

  int64_t const do_batch_off = is_varlen
      ? int64_t(q_start) * params.do_strideM
      : int64_t(bidb) * params.do_strideB;
  int64_t const o_batch_off = is_varlen
      ? int64_t(q_start) * params.o_strideM
      : int64_t(bidb) * params.o_strideB;

  Element const* do_row = reinterpret_cast<Element const*>(params.do_ptr) +
      do_batch_off + int64_t(bidh) * params.do_strideH +
      int64_t(row) * params.do_strideM;
  Element const* o_row = reinterpret_cast<Element const*>(params.o_ptr) +
      o_batch_off + int64_t(bidh) * params.o_strideH +
      int64_t(row) * params.o_strideM;

  float acc = 0.f;
  int const head_dim_v = params.head_dim_v;
  for (int d = 0; d < head_dim_v; ++d) {
    acc += float(do_row[d]) * float(o_row[d]);
  }
  delta_base[row] = acc;
#else
  (void)params;
#endif
}

}  // namespace mem_eff_cutlass3
