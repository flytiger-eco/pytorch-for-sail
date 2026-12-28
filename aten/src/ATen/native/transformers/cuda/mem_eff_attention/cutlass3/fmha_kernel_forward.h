// PPU0010 forward kernel (non-AIU, single-stage mainloop).
// Adapted from flex-flash-attention csrc/flex_flash_attention_fwd_kernel_sm80.h
// and hopper/mainloop_fwd_sm80.hpp (dense/varlen, non-PackGQA path), extended
// with attention bias, causal masks and the LSE padding contract.
#pragma once

#include <cuda_runtime.h>

#include <cute/tensor.hpp>
#include <cutlass/numeric_types.h>

#include "fmha_api.h"
#include "fmha_softmax.h"
#include "fmha_traits.h"
#include "fmha_utils.h"

namespace mem_eff_cutlass3 {

using namespace cute;

template <typename Traits>
CUTLASS_DEVICE void fmha_fwd_device(FmhaFwdParams const& params, char* smem_raw) {
#if defined(__HGGC_ARCH__) && (__HGGC_ARCH__ == 100 || __HGGC_ARCH__ == 150 || __HGGC_ARCH__ == 170)
  using Element = typename Traits::Element;
  using TiledMma = typename Traits::TiledMma;
  using TensorStorage = typename Traits::TensorStorage;
  using TileShape_MNK = typename Traits::TileShape_MNK;
  using TileShape_MNK_PV = typename Traits::TileShape_MNK_PV;
  using SmemLayoutQ = typename Traits::SmemLayoutQ;
  using SmemLayoutK = typename Traits::SmemLayoutK;
  using SmemLayoutV = typename Traits::SmemLayoutV;
  using SmemLayoutVt = typename Traits::SmemLayoutVt;
  using SmemLayoutP = typename Traits::SmemLayoutP;
  using SmemCopyAtomQ = typename Traits::SmemCopyAtomQ;
  using SmemCopyAtomK = typename Traits::SmemCopyAtomK;
  using SmemCopyAtomKVt = typename Traits::SmemCopyAtomKVt;
  using R2SCopyAtom = typename Traits::R2SCopyAtom;
  using GmemTiledCopyQ = typename Traits::GmemTiledCopyQ;
  using GmemTiledCopyKV = typename Traits::GmemTiledCopyKV;

  static constexpr int kBlockM = Traits::kBlockM;
  static constexpr int kBlockN = Traits::kBlockN;
  static constexpr int kBlockKGmem = Traits::kBlockKGmem;
  static constexpr int kHeadDim = Traits::kHeadDim;
  static constexpr int kHeadDimV = Traits::kHeadDimV;
  static constexpr int kStages = Traits::kStages;
  static constexpr bool Q_in_regs = Traits::Q_in_regs;
  static constexpr bool UseAIU = Traits::UseAIU;
  static constexpr int NumMmaThreads = Traits::NumMmaThreads;

  TensorStorage& shared_storage = *reinterpret_cast<TensorStorage*>(smem_raw);

  int const thread_idx = threadIdx.x;
  int const m_block = blockIdx.x;
  int const bidh = blockIdx.y;
  int const bidb = blockIdx.z;

  // Resolve the philox stream (eager: baked scalars, capture: device ptrs)
  // before any early return so the captured stream is always published.
  uint64_t rng_seed = params.rng_seed;
  uint64_t rng_offset = params.rng_offset;
  if (params.use_dropout && params.rng_captured) {
    rng_seed = static_cast<uint64_t>(*params.rng_seed_in);
    rng_offset = static_cast<uint64_t>(*params.rng_offset_in) +
        params.rng_offset_intragraph;
    if (thread_idx == 0 && m_block == 0 && bidh == 0 && bidb == 0) {
      *params.rng_seed_out = static_cast<int64_t>(rng_seed);
      *params.rng_offset_out = static_cast<int64_t>(rng_offset);
    }
  }

  bool const is_varlen = params.cu_seqlens_q != nullptr;
  int q_start = 0;
  int k_start = 0;
  int seqlen_q = params.seqlen_q;
  int seqlen_k = params.seqlen_k;
  if (is_varlen) {
    q_start = params.cu_seqlens_q[bidb];
    k_start = params.cu_seqlens_k[bidb];
    seqlen_q = params.cu_seqlens_q[bidb + 1] - q_start;
    if (params.seqlen_k_ptr != nullptr) {
      // Clamp to this batch's K/V span so malformed values cannot read past
      // the segment or produce negative extents.
      int const k_span = params.cu_seqlens_k[bidb + 1] - k_start;
      seqlen_k = min(max(params.seqlen_k_ptr[bidb], 0), k_span);
    } else {
      seqlen_k = params.cu_seqlens_k[bidb + 1] - k_start;
    }
  }
  int const row_base = m_block * kBlockM;

  // Head-major LSE pointer for this (batch, head); rows are batch-local.
  float* lse_base = params.lse_ptr != nullptr
      ? params.lse_ptr + int64_t(bidb) * params.lse_strideB +
          int64_t(bidh) * params.lse_strideH
      : nullptr;

  // Blocks entirely beyond this batch's query length only contribute LSE
  // padding rows (varlen batches shorter than max_seqlen_q).
  if (row_base >= seqlen_q) {
    if (lse_base != nullptr) {
      for (int r = thread_idx; r < kBlockM; r += NumMmaThreads) {
        int const row = row_base + r;
        if (row >= seqlen_q && row < params.lse_dim) {
          lse_base[row] = INFINITY;
        }
      }
    }
    return;
  }

  // Dense (BMHK) uses batch strides; varlen (1MHK) offsets rows by token start.
  auto batch_row_off = [&](int64_t strideB, int64_t strideM, int start) -> int64_t {
    return is_varlen ? (int64_t(start) * strideM) : (int64_t(bidb) * strideB);
  };

  // ── Shared memory tensors ────────────────────────────────────────────────
  Tensor sQ = make_tensor(make_smem_ptr(shared_storage.smem_q.data()), SmemLayoutQ{});
  Tensor sK = make_tensor(make_smem_ptr(shared_storage.smem_k.data()), SmemLayoutK{});
  Tensor sV = make_tensor(make_smem_ptr(shared_storage.smem_v.data()), SmemLayoutV{});
  Tensor sVt = make_tensor(make_smem_ptr(shared_storage.smem_v.data()), SmemLayoutVt{});
  Tensor sP = make_tensor(make_smem_ptr(shared_storage.smem_p.data()), SmemLayoutP{});

  // ── Global memory tensors ────────────────────────────────────────────────
  Element const* q_base = reinterpret_cast<Element const*>(params.q_ptr) +
      batch_row_off(params.q_strideB, params.q_strideM, q_start) +
      int64_t(bidh) * params.q_strideH;
  Element const* k_base = reinterpret_cast<Element const*>(params.k_ptr) +
      batch_row_off(params.k_strideB, params.k_strideM, k_start) +
      int64_t(bidh) * params.k_strideH;
  Element const* v_base = reinterpret_cast<Element const*>(params.v_ptr) +
      batch_row_off(params.v_strideB, params.v_strideM, k_start) +
      int64_t(bidh) * params.v_strideH;
  Element* o_base = reinterpret_cast<Element*>(params.o_ptr) +
      batch_row_off(params.o_strideB, params.o_strideM, q_start) +
      int64_t(bidh) * params.o_strideH;
  Element const* bias_base = nullptr;
  if (params.bias_ptr != nullptr) {
    bias_base = reinterpret_cast<Element const*>(params.bias_ptr) +
        int64_t(bidb) * params.bias_strideB + int64_t(bidh) * params.bias_strideH;
  }

  int const num_n_blocks = (seqlen_k + kBlockN - 1) / kBlockN;

  // Degenerate batch with zero keys: O = 0, valid LSE rows are 0.
  if (num_n_blocks == 0) {
    for (int r = thread_idx; r < kBlockM; r += NumMmaThreads) {
      int const row = row_base + r;
      if (row < seqlen_q) {
        Element* orow = o_base + int64_t(row) * params.o_strideM;
        for (int c = 0; c < params.head_dim_v; ++c) {
          orow[c] = Element(0.f);
        }
      }
      if (lse_base != nullptr && row < params.lse_dim) {
        lse_base[row] = (row < seqlen_q) ? 0.f : INFINITY;
      }
    }
    return;
  }

  Tensor mQ = make_tensor(
      make_gmem_ptr(q_base),
      make_shape(seqlen_q, params.head_dim),
      make_stride(params.q_strideM, _1{}));
  Tensor mK = make_tensor(
      make_gmem_ptr(k_base),
      make_shape(seqlen_k, params.head_dim),
      make_stride(params.k_strideM, _1{}));
  Tensor mV = make_tensor(
      make_gmem_ptr(v_base),
      make_shape(seqlen_k, params.head_dim_v),
      make_stride(params.v_strideM, _1{}));

  Tensor gQ = [&]() -> auto {
    if constexpr (UseAIU) {
      return local_tile(
          make_mix_tensor_like(mQ), select<0, 2>(TileShape_MNK{}),
          make_coord(m_block, _0{}));  // (M, K)
    } else {
      return local_tile(
          mQ, select<0, 2>(TileShape_MNK{}), make_coord(m_block, _0{}));  // (M, K)
    }
  }();
  Tensor gK = [&]() -> auto {
    if constexpr (UseAIU) {
      return local_tile(
          make_mix_tensor_like(mK), select<1, 2>(TileShape_MNK{}),
          make_coord(_, _0{}));  // (N, K, _)
    } else {
      return local_tile(
          mK, select<1, 2>(TileShape_MNK{}), make_coord(_, _0{}));  // (N, K, _)
    }
  }();
  Tensor gV = [&]() -> auto {
    if constexpr (UseAIU) {
      return local_tile(
          make_mix_tensor_like(mV), select<2, 1>(TileShape_MNK_PV{}),
          make_coord(_, _0{}));  // (N, K, _)
    } else {
      return local_tile(
          mV, select<2, 1>(TileShape_MNK_PV{}), make_coord(_, _0{}));  // (N, K, _)
    }
  }();

  // ── Gmem tiled copy ──────────────────────────────────────────────────────
  GmemTiledCopyQ gmem_tiled_copy_Q;
  GmemTiledCopyKV gmem_tiled_copy_K;
  GmemTiledCopyKV gmem_tiled_copy_V;
  if constexpr (UseAIU) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
    gmem_tiled_copy_Q.desc_ =
        AiuDesc{nullptr, seqlen_q, params.head_dim, 0, 0, 0, int(params.q_strideM)};
    gmem_tiled_copy_K.desc_ =
        AiuDesc{nullptr, seqlen_k, params.head_dim, 0, 0, 0, int(params.k_strideM)};
    gmem_tiled_copy_V.desc_ =
        AiuDesc{nullptr, seqlen_k, params.head_dim_v, 0, 0, 0, int(params.v_strideM)};
#else
    gmem_tiled_copy_Q.desc_ =
        AiuDesc{nullptr, seqlen_q, int(params.q_strideM), kBlockM, kBlockKGmem, 0};
    gmem_tiled_copy_K.desc_ =
        AiuDesc{nullptr, seqlen_k, int(params.k_strideM), kBlockN, kBlockKGmem, 0};
    gmem_tiled_copy_V.desc_ =
        AiuDesc{nullptr, seqlen_k, int(params.v_strideM), kBlockN, kBlockKGmem, 0};
#endif
  }

  auto gmem_thr_copy_Q = gmem_tiled_copy_Q.get_thread_slice(thread_idx);
  auto gmem_thr_copy_K = gmem_tiled_copy_K.get_thread_slice(thread_idx);
  auto gmem_thr_copy_V = gmem_tiled_copy_V.get_thread_slice(thread_idx);
  auto gmem_thr0_copy_Q = gmem_tiled_copy_Q.get_thread_slice(_0{});
  auto gmem_thr0_copy_K = gmem_tiled_copy_K.get_thread_slice(_0{});
  auto gmem_thr0_copy_V = gmem_tiled_copy_V.get_thread_slice(_0{});

  Tensor tKgK = gmem_thr_copy_K.partition_S(gK);
  Tensor tKsK = gmem_thr_copy_K.partition_D(sK);
  Tensor tVgV = gmem_thr_copy_V.partition_S(gV);
  Tensor tVsV = gmem_thr_copy_V.partition_D(sV);

  // ── MMA fragments ────────────────────────────────────────────────────────
  TiledMma tiled_mma;
  auto thr_mma = tiled_mma.get_slice(thread_idx);
  Tensor tSrQ = thr_mma.partition_fragment_A(sQ);
  Tensor tSrK = thr_mma.partition_fragment_B(sK(_, _, _0{}));
  Tensor tOrV = thr_mma.partition_fragment_B(sVt(_, _, _0{}));
  Tensor tSrS = partition_fragment_C(tiled_mma, select<0, 1>(TileShape_MNK{}));
  Tensor tOrO = partition_fragment_C(tiled_mma, select<0, 1>(TileShape_MNK_PV{}));

  // ── Smem -> MMA copy atoms ───────────────────────────────────────────────
  int const smem_thread_idx = [&]() -> int {
    if constexpr (UseAIU) {
      return __ppu_read_firstlane(thread_idx / 32) * 32;
    } else {
      return thread_idx;
    }
  }();
  auto smem_tiled_copy_Q = make_tiled_copy_A(SmemCopyAtomQ{}, tiled_mma);
  auto smem_thr_copy_Q = smem_tiled_copy_Q.get_thread_slice(smem_thread_idx);
  auto smem_tiled_copy_K = make_tiled_copy_B(SmemCopyAtomK{}, tiled_mma);
  auto smem_thr_copy_K = smem_tiled_copy_K.get_thread_slice(smem_thread_idx);
  auto smem_tiled_copy_V = make_tiled_copy_B(SmemCopyAtomKVt{}, tiled_mma);
  auto smem_thr_copy_V = smem_tiled_copy_V.get_thread_slice(smem_thread_idx);

  Tensor tSsQ = [&]() -> auto {
    if constexpr (UseAIU) {
      return smem_thr_copy_Q.partition_S(make_mix_tensor_like(sQ));
    } else {
      return smem_thr_copy_Q.partition_S(sQ);
    }
  }();
  Tensor tSsK = [&]() -> auto {
    if constexpr (UseAIU) {
      return smem_thr_copy_K.partition_S(make_mix_tensor_like(sK));
    } else {
      return smem_thr_copy_K.partition_S(sK);
    }
  }();
  Tensor tOsVt = [&]() -> auto {
    if constexpr (UseAIU) {
      return smem_thr_copy_V.partition_S(make_mix_tensor_like(sVt));
    } else {
      return smem_thr_copy_V.partition_S(sVt);
    }
  }();

  // P staging (only exercised by the f32 path).
  Tensor tPsP_copy = smem_thr_copy_Q.partition_S(sP);
  Tensor tQr_P = thr_mma.partition_fragment_A(sP);
  auto r2s_tiled_copy = make_tiled_copy_C(R2SCopyAtom{}, tiled_mma);
  auto r2s_thr_copy = r2s_tiled_copy.get_thread_slice(thread_idx);
  Tensor tPsP_r2s = r2s_thr_copy.partition_D(sP);

  // ── K/V predicates (bound check on head_dim) ─────────────────────────────
  Tensor cK = make_identity_tensor(select<1, 2>(TileShape_MNK{}));
  Tensor tKcK = gmem_thr_copy_K.partition_S(cK);
  Tensor t0KcK = gmem_thr0_copy_K.partition_S(cK);
  Tensor tKpK = make_tensor<bool>(make_shape(size<2>(tKsK)));
  #pragma unroll
  for (int k = 0; k < size(tKpK); ++k) {
    tKpK(k) = get<1>(tKcK(_0{}, _0{}, k)) < params.head_dim;
  }

  Tensor cV = make_identity_tensor(select<2, 1>(TileShape_MNK_PV{}));
  Tensor tVcV = gmem_thr_copy_V.partition_S(cV);
  Tensor t0VcV = gmem_thr0_copy_V.partition_S(cV);
  Tensor tVpV = make_tensor<bool>(make_shape(size<2>(tVsV)));
  #pragma unroll
  for (int k = 0; k < size(tVpV); ++k) {
    tVpV(k) = get<1>(tVcV(_0{}, _0{}, k)) < params.head_dim_v;
  }

  // ── Load Q once per work tile ────────────────────────────────────────────
  {
    Tensor tQgQ = gmem_thr_copy_Q.partition_S(gQ);
    Tensor tQsQ = gmem_thr_copy_Q.partition_D(sQ);
    Tensor cQ = make_identity_tensor(select<0, 2>(TileShape_MNK{}));
    Tensor tQcQ = gmem_thr_copy_Q.partition_S(cQ);
    Tensor t0QcQ = gmem_thr0_copy_Q.partition_S(cQ);
    Tensor tQpQ = make_tensor<bool>(make_shape(size<2>(tQsQ)));
    #pragma unroll
    for (int k = 0; k < size(tQpQ); ++k) {
      tQpQ(k) = get<1>(tQcQ(_0{}, _0{}, k)) < params.head_dim;
    }
    copy</*Is_even_MN=*/UseAIU, /*Is_even_K=*/false, /*Clear_OOB_MN=*/true, /*Clear_OOB_K=*/true>(
        gmem_tiled_copy_Q, tQgQ, tQsQ, t0QcQ, tQpQ,
        seqlen_q - m_block * kBlockM - int(get<0>(tQcQ(_0{}, _0{}, _0{}))));
    cute::cp_async_fence();
    cp_async_wait<0>();
    __syncthreads();
  }

  // Hoist Q into registers (Q shares smem with V in that config).
  if constexpr (Q_in_regs) {
    Tensor tSrQ_copy_view = smem_thr_copy_Q.retile_D(tSrQ);
    cute::copy(smem_tiled_copy_Q, tSsQ, tSrQ_copy_view);
  }

  auto load_K_block = [&](int const nb) {
    Tensor tKsK_cur = tKsK(_, _, _, 0);
    copy</*Is_even_MN=*/UseAIU, /*Is_even_K=*/false, /*Clear_OOB_MN=*/true, /*Clear_OOB_K=*/true>(
        gmem_tiled_copy_K, tKgK(_, _, _, nb), tKsK_cur, t0KcK, tKpK,
        seqlen_k - nb * kBlockN - int(get<0>(tKcK(_0{}, _0{}, _0{}))));
  };
  auto load_V_block = [&](int const nb) {
    Tensor tVsV_cur = tVsV(_, _, _, 0);
    copy</*Is_even_MN=*/UseAIU, /*Is_even_K=*/false, /*Clear_OOB_MN=*/true, /*Clear_OOB_K=*/true>(
        gmem_tiled_copy_V, tVgV(_, _, _, nb), tVsV_cur, t0VcV, tVpV,
        seqlen_k - nb * kBlockN - int(get<0>(tVcV(_0{}, _0{}, _0{}))));
  };

  clear(tOrO);

  static constexpr int kNRows = 2 * (2 * kBlockM / NumMmaThreads);
  // Scores are pre-scaled and converted to log2 domain, so softmax scale is 1.
  Softmax<kNRows, 0> softmax(1.0f);

  Tensor cS_tile = make_identity_tensor(Shape<Int<kBlockM>, Int<kBlockN>>{});
  Tensor tScS = thr_mma.partition_C(cS_tile);
  Tensor tScS_rowcol = make_tensor(tScS.data(), convert_layout_acc_rowcol(tScS.layout()));
  Tensor tSrS_rowcol = make_tensor(tSrS.data(), convert_layout_acc_rowcol(tSrS.layout()));
  int const causal_offset =
      (params.custom_mask_type == 2) ? (seqlen_k - seqlen_q) : 0;

  // Prologue: prefetch first K block within the active [start, end) range.
  // Causal masks bound the columns from above; local windows bound them from
  // below. Blocks outside the range have no valid element and are skipped.
  bool const has_causal =
      (params.custom_mask_type == 1 || params.custom_mask_type == 2);
  int const row_last = min(row_base + kBlockM - 1, seqlen_q - 1);
  int n_block_end = num_n_blocks;
  if (has_causal) {
    int const col_max = row_last + causal_offset;
    n_block_end = (col_max < 0)
        ? 0
        : min(num_n_blocks, col_max / kBlockN + 1);
  }
  int n_block_start = 0;
  if (params.window_size_left > 0) {
    int const col_min =
        row_base + causal_offset - params.window_size_left + 1;
    if (col_min > 0) {
      n_block_start = min(n_block_end, col_min / kBlockN);
    }
  }
  if (n_block_start >= n_block_end) {
    cute::fill(softmax.row_max, -INFINITY);
    cute::fill(softmax.row_sum, 0.f);
  } else {
    load_K_block(n_block_start);
    cute::cp_async_fence();
  }

  for (int n_block = n_block_start; n_block < n_block_end; ++n_block) {
    clear(tSrS);
    cp_async_wait<0>();
    __syncthreads();

    // gemm QK: tSrS = Q @ K^T; hook issues V[n_block] load inside the MMA.
    auto load_V_cur = [&]() {
      load_V_block(n_block);
      cute::cp_async_fence();
    };
    gemm_sm80</*A_in_regs=*/Q_in_regs, /*B_in_regs=*/false>(
        tSrS, tSrQ, tSrK, tSsQ, tSsK(_, _, _, 0), tiled_mma,
        smem_tiled_copy_Q, smem_tiled_copy_K, smem_thr_copy_Q, smem_thr_copy_K, load_V_cur);

    __syncthreads();
    if (n_block + 1 < n_block_end) {
      load_K_block(n_block + 1);
    }
    cute::cp_async_fence();

    // Scale to log2 domain, add bias (unscaled, matching legacy mem_eff) and
    // apply OOB / causal mask.
    #pragma unroll
    for (int mi = 0; mi < size<0>(tSrS_rowcol); ++mi) {
      #pragma unroll
      for (int ni = 0; ni < size<1>(tSrS_rowcol); ++ni) {
        int const row = row_base + int(get<0>(tScS_rowcol(mi, ni)));
        int const col = n_block * kBlockN + int(get<1>(tScS_rowcol(mi, ni)));
        bool valid = (row < seqlen_q) && (col < seqlen_k);
        float val = tSrS_rowcol(mi, ni) * params.softmax_scale_log2;
        if (valid) {
          if (bias_base != nullptr) {
            val += float(bias_base[int64_t(row) * params.bias_strideM + int64_t(col)]) *
                kFmhaLog2e;
          }
          if ((params.custom_mask_type == 1 || params.custom_mask_type == 2) &&
              col > row + causal_offset) {
            valid = false;
          }
          if (valid && params.window_size_left > 0 &&
              col <= row + causal_offset - params.window_size_left) {
            valid = false;
          }
        }
        tSrS_rowcol(mi, ni) = valid ? val : -INFINITY;
      }
    }

    if (n_block == n_block_start) {
      softmax.template max_get_scale</*Is_first=*/true, /*Check_inf=*/true>(tSrS);
      softmax.template online_softmax</*Is_first=*/true, /*Check_inf=*/true>(tSrS);
    } else {
      auto scores_scale = softmax.template max_get_scale</*Is_first=*/false, /*Check_inf=*/true>(tSrS);
      softmax.template online_softmax</*Is_first=*/false, /*Check_inf=*/true>(tSrS);
      softmax.rescale_o(tOrO, scores_scale);
    }

    // Apply dropout to the (unnormalized) softmax probabilities. The LSE /
    // row_sum are computed from the un-dropped scores (matching legacy).
    // Masked positions are already 0 and stay 0.
    if (params.use_dropout) {
      // Match the legacy stream offset layout:
      // (batch * num_heads + head) * seqlen_q * seqlen_k.
      uint64_t const dropout_offset_bh = rng_offset +
          (uint64_t(int64_t(bidb)) * uint64_t(params.num_heads) +
           uint64_t(int64_t(bidh))) *
              uint64_t(params.seqlen_q) * uint64_t(params.seqlen_k);
      #pragma unroll
      for (int mi = 0; mi < size<0>(tSrS_rowcol); ++mi) {
        #pragma unroll
        for (int ni = 0; ni < size<1>(tSrS_rowcol); ++ni) {
          int const row = row_base + int(get<0>(tScS_rowcol(mi, ni)));
          int const col = n_block * kBlockN + int(get<1>(tScS_rowcol(mi, ni)));
          float const z = fmha_dropout_z(
              rng_seed, dropout_offset_bh, row, col, params.seqlen_k,
              params.dropout_prob, params.dropout_scale);
          tSrS_rowcol(mi, ni) *= z;
        }
      }
    }

    if constexpr (sizeof(Element) == 4) {
      // Native f32 MMA uses K=8; stage P through smem for the PV gemm.
      Tensor rP = make_tensor_like<Element>(tSrS);
      convert_type_out(tSrS, rP);
      Tensor tPaP = r2s_thr_copy.retile_S(rP);
      cute::copy(r2s_tiled_copy, tPaP, tPsP_r2s);
      cp_async_wait<1>();
      __syncthreads();
      gemm_sm80</*A_in_regs=*/false, /*B_in_regs=*/false>(
          tOrO, tQr_P, tOrV, tPsP_copy, tOsVt(_, _, _, 0), tiled_mma,
          smem_tiled_copy_Q, smem_tiled_copy_V, smem_thr_copy_Q, smem_thr_copy_V,
          nullptr);
    } else {
      // P (softmax probabilities) is the A operand of the PV gemm and must be
      // in the arch A register layout. On PPU0015 the fp32 accumulator layout
      // already equals the 16-bit A layout, so only the type is converted.
      // On PPU0010 the identity-MMA conversion in convert_acc also rearranges
      // the registers into the A layout.
      [[maybe_unused]] constexpr int kAccNumel = decltype(size(tSrS))::value;
      [[maybe_unused]] cutlass::Array<Element, kAccNumel> tOrP_acc_storage;
      Tensor tOrP = [&]() -> auto {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
        Tensor tOrP_acc = make_tensor(tSrS.data(), convert_layout_acc_Aregs<TiledMma>(tSrS.layout()));
        Tensor tOrP_out = make_tensor_like<Element>(tOrP_acc);
        convert_type_out(tOrP_acc, tOrP_out);
        return tOrP_out;
#else
        convert_acc<Element>(tSrS, tOrP_acc_storage);
        return make_tensor(
            make_rmem_ptr<Element>(tOrP_acc_storage.data()),
            make_layout(get<0>(tSrQ.layout()), get<1>(tSrS.layout()), get<2>(tSrS.layout())));
#endif
      }();

      cp_async_wait<1>();
      __syncthreads();
      gemm_rs_sm80(tOrO, tOrP, tOrV, tOsVt(_, _, _, 0), tiled_mma, smem_tiled_copy_V, smem_thr_copy_V);
    }
  }

  auto scores_scale = softmax.finalize();
  softmax.rescale_o(tOrO, scores_scale);

  // ── Epilogue: write O (scalar) and LSE ───────────────────────────────────
  Tensor tOrO_out = make_tensor_like<Element>(tOrO);
  convert_type_out(tOrO, tOrO_out);

  Tensor taccOcO = thr_mma.partition_C(make_identity_tensor(select<0, 1>(TileShape_MNK_PV{})));
  Tensor taccOcO_rowcol = make_tensor(taccOcO.data(), convert_layout_acc_rowcol(taccOcO.layout()));
  Tensor taccOcO_row = taccOcO_rowcol(_, _0{});
  CUTE_STATIC_ASSERT_V(size(softmax.row_sum) == size(taccOcO_row));

  Tensor tOrO_rowcol = make_tensor(tOrO_out.data(), convert_layout_acc_rowcol(tOrO_out.layout()));
  #pragma unroll
  for (int mi = 0; mi < size<0>(tOrO_rowcol); ++mi) {
    int const row = row_base + int(get<0>(taccOcO_rowcol(mi, _0{})));
    if (row < seqlen_q) {
      #pragma unroll
      for (int ni = 0; ni < size<1>(tOrO_rowcol); ++ni) {
        int const col = int(get<1>(taccOcO_rowcol(mi, ni)));
        if (col < params.head_dim_v) {
          o_base[int64_t(row) * params.o_strideM + col] = tOrO_rowcol(mi, ni);
        }
      }
    }
  }

  if (lse_base != nullptr) {
    #pragma unroll
    for (int mi = 0; mi < size(softmax.row_sum); ++mi) {
      int const row = row_base + int(get<0>(taccOcO_row(mi)));
      if (get<1>(taccOcO_row(_0{})) == 0 && row < seqlen_q) {
        float const v = softmax.row_sum(mi);
        lse_base[row] = (v == -INFINITY) ? 0.f : v;
      }
    }
    // Padding rows in [seqlen_q, lse_dim) are filled with +inf.
    for (int r = thread_idx; r < kBlockM; r += NumMmaThreads) {
      int const row = row_base + r;
      if (row >= seqlen_q && row < params.lse_dim) {
        lse_base[row] = INFINITY;
      }
    }
  }
#else
  // No kernel body is compiled for this __HGGC_ARCH__ and the host launchers
  // report success: trap instead of returning with the output unwritten.
  (void)smem_raw;
  __trap();
#endif
}

}  // namespace mem_eff_cutlass3
