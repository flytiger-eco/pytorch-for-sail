// PPU0010 backward kernels (non-AIU, single-stage mainloop):
//   fmha_bwd_dq_device  : accumulates dQ = (dS * K) * scale, one block per
//                         (m_block, head, batch), loops over n_blocks.
//   fmha_bwd_dkv_device : accumulates dK = (dS^T * Q) * scale and
//                         dV = P^T * dO, one block per (n_block, head, batch),
//                         loops over m_blocks.
// Adapted from flex-flash-attention hopper/mainloop_bwd_sm80.hpp (PPU0010
// path, SdP/dKV/dQ swapAB disabled, deterministic accumulation, no dropout).
#pragma once

#include <cuda_runtime.h>

#include <cute/tensor.hpp>
#include <cutlass/numeric_types.h>

#include "fmha_api.h"
#include "fmha_postprocess.h"
#include "fmha_preprocess.h"
#include "fmha_softmax.h"
#include "fmha_traits.h"
#include "fmha_utils.h"

namespace mem_eff_cutlass3 {

using namespace cute;

template <typename Traits>
CUTLASS_DEVICE void fmha_bwd_dq_device(FmhaBwdParams const& params, char* smem_raw) {
#if defined(__HGGC_ARCH__) && (__HGGC_ARCH__ == 100 || __HGGC_ARCH__ == 150 || __HGGC_ARCH__ == 170)
  using Element = typename Traits::Element;
  using TiledMma = typename Traits::TiledMma;
  using TensorStorage = typename Traits::TensorStorageDQ;
  using TileShape_MNK = typename Traits::TileShape_MNK;
  using TileShape_MNKV = typename Traits::TileShape_MNKV;
  using SmemLayoutQ = typename Traits::SmemLayoutQ;
  using SmemLayoutdO = typename Traits::SmemLayoutdO;
  using SmemLayoutKStaged = typename Traits::SmemLayoutKStaged;
  using SmemLayoutVStaged = typename Traits::SmemLayoutVStaged;
  using SmemLayoutKtStaged = typename Traits::SmemLayoutKtStaged;
  using SmemLayoutPdS = typename Traits::SmemLayoutPdS;
  using SmemCopyAtom = typename Traits::SmemCopyAtom;
  using SmemCopyAtomTransposed = typename Traits::SmemCopyAtomTransposed;
  using R2SCopyAtom = typename Traits::R2SCopyAtom;
  using GmemTiledCopyQKV = typename Traits::GmemTiledCopyQKV;

  static constexpr int kBlockM = Traits::kBlockM;
  static constexpr int kBlockN = Traits::kBlockN;
  static constexpr int kStages = Traits::kStages;
  static constexpr int kHeadDim = Traits::kHeadDim;
  static constexpr int kHeadDimV = Traits::kHeadDimV;
  static constexpr int NumMmaThreads = Traits::NumMmaThreads;

  TensorStorage& shared_storage = *reinterpret_cast<TensorStorage*>(smem_raw);

  int const thread_idx = threadIdx.x;
  int const m_block = blockIdx.x;
  int const bidh = blockIdx.y;
  int const bidb = blockIdx.z;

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
  if (row_base >= seqlen_q) {
    return;
  }

  uint64_t rng_seed = params.rng_seed;
  uint64_t rng_offset = params.rng_offset;
  if (params.use_dropout && params.rng_captured) {
    rng_seed = static_cast<uint64_t>(*params.rng_seed_in);
    rng_offset = static_cast<uint64_t>(*params.rng_offset_in) +
        params.rng_offset_intragraph;
  }
  uint64_t const dropout_offset_bh = rng_offset +
      (uint64_t(int64_t(bidb)) * uint64_t(params.num_heads) +
       uint64_t(int64_t(bidh))) *
          uint64_t(params.seqlen_q) * uint64_t(params.seqlen_k);

  auto batch_row_off = [&](int64_t strideB, int64_t strideM, int start) -> int64_t {
    return is_varlen ? (int64_t(start) * strideM) : (int64_t(bidb) * strideB);
  };

  Element const* q_base = reinterpret_cast<Element const*>(params.q_ptr) +
      batch_row_off(params.q_strideB, params.q_strideM, q_start) +
      int64_t(bidh) * params.q_strideH;
  Element const* k_base = reinterpret_cast<Element const*>(params.k_ptr) +
      batch_row_off(params.k_strideB, params.k_strideM, k_start) +
      int64_t(bidh) * params.k_strideH;
  Element const* v_base = reinterpret_cast<Element const*>(params.v_ptr) +
      batch_row_off(params.v_strideB, params.v_strideM, k_start) +
      int64_t(bidh) * params.v_strideH;
  Element const* do_base = reinterpret_cast<Element const*>(params.do_ptr) +
      batch_row_off(params.do_strideB, params.do_strideM, q_start) +
      int64_t(bidh) * params.do_strideH;
  Element* dq_base = reinterpret_cast<Element*>(params.dq_ptr) +
      batch_row_off(params.dq_strideB, params.dq_strideM, q_start) +
      int64_t(bidh) * params.dq_strideH;

  float const* lse_base = params.lse_ptr +
      int64_t(bidb) * params.lse_strideB + int64_t(bidh) * params.lse_strideH;
  float const* delta_base = params.delta_ptr +
      int64_t(bidb) * params.delta_strideB + int64_t(bidh) * params.delta_strideH;
  Element const* bias_base = nullptr;
  if (params.bias_ptr != nullptr) {
    bias_base = reinterpret_cast<Element const*>(params.bias_ptr) +
        int64_t(bidb) * params.bias_strideB + int64_t(bidh) * params.bias_strideH;
  }
  Element* grad_bias_base = nullptr;
  if (params.grad_bias_ptr != nullptr) {
    grad_bias_base = reinterpret_cast<Element*>(params.grad_bias_ptr) +
        int64_t(bidb) * params.gb_strideB + int64_t(bidh) * params.gb_strideH;
  }

  // ── Shared memory tensors ────────────────────────────────────────────────
  Tensor sQ = make_tensor(make_smem_ptr(shared_storage.smem_q.data()), SmemLayoutQ{});
  Tensor sdO = make_tensor(make_smem_ptr(shared_storage.smem_do.data()), SmemLayoutdO{});
  Tensor sK = make_tensor(make_smem_ptr(shared_storage.smem_k.data()), SmemLayoutKStaged{});
  Tensor sV = make_tensor(make_smem_ptr(shared_storage.smem_v.data()), SmemLayoutVStaged{});
  Tensor sKt = make_tensor(make_smem_ptr(shared_storage.smem_k.data()), SmemLayoutKtStaged{});
  Tensor sdS = make_tensor(make_smem_ptr(shared_storage.smem_ds.data()), SmemLayoutPdS{});

  // ── Global memory tensors ────────────────────────────────────────────────
  Tensor mQ = make_tensor(
      make_gmem_ptr(q_base),
      make_shape(seqlen_q, params.head_dim),
      make_stride(params.q_strideM, _1{}));
  Tensor mdO = make_tensor(
      make_gmem_ptr(do_base),
      make_shape(seqlen_q, params.head_dim_v),
      make_stride(params.do_strideM, _1{}));
  Tensor mK = make_tensor(
      make_gmem_ptr(k_base),
      make_shape(seqlen_k, params.head_dim),
      make_stride(params.k_strideM, _1{}));
  Tensor mV = make_tensor(
      make_gmem_ptr(v_base),
      make_shape(seqlen_k, params.head_dim_v),
      make_stride(params.v_strideM, _1{}));

  Tensor gQ = local_tile(
      mQ, select<0, 2>(TileShape_MNK{}), make_coord(m_block, _0{}));  // (M, K)
  Tensor gdO = local_tile(
      mdO, select<0, 2>(TileShape_MNKV{}), make_coord(m_block, _0{}));  // (M, Kv)
  Tensor gK = local_tile(
      mK, select<1, 2>(TileShape_MNK{}), make_coord(_, _0{}));  // (N, K, _)
  Tensor gV = local_tile(
      mV, select<1, 2>(TileShape_MNKV{}), make_coord(_, _0{}));  // (N, Kv, _)

  // ── Gmem tiled copy + predicates ─────────────────────────────────────────
  GmemTiledCopyQKV gmem_tiled_copy;
  auto gmem_thr = gmem_tiled_copy.get_thread_slice(thread_idx);
  auto gmem_thr0 = gmem_tiled_copy.get_thread_slice(_0{});

  Tensor tQgQ = gmem_thr.partition_S(gQ);
  Tensor tQsQ_g = gmem_thr.partition_D(sQ);
  Tensor tdOgdO = gmem_thr.partition_S(gdO);
  Tensor tdOsdO_g = gmem_thr.partition_D(sdO);
  Tensor tKgK = gmem_thr.partition_S(gK);  // (CPY, N, K, nblocks)
  Tensor tKsK_g = gmem_thr.partition_D(sK);
  Tensor tVgV = gmem_thr.partition_S(gV);
  Tensor tVsV_g = gmem_thr.partition_D(sV);

  Tensor cQ = make_identity_tensor(select<0, 2>(TileShape_MNK{}));
  Tensor tQcQ = gmem_thr.partition_S(cQ);
  Tensor t0QcQ = gmem_thr0.partition_S(cQ);
  Tensor tQpQ = make_tensor<bool>(make_shape(size<2>(tQsQ_g)));
  #pragma unroll
  for (int k = 0; k < size(tQpQ); ++k) {
    tQpQ(k) = get<1>(tQcQ(_0{}, _0{}, k)) < params.head_dim;
  }

  Tensor cO = make_identity_tensor(select<0, 2>(TileShape_MNKV{}));
  Tensor tOcO = gmem_thr.partition_S(cO);
  Tensor t0OcO = gmem_thr0.partition_S(cO);
  Tensor tOpdO = make_tensor<bool>(make_shape(size<2>(tdOsdO_g)));
  #pragma unroll
  for (int k = 0; k < size(tOpdO); ++k) {
    tOpdO(k) = get<1>(tOcO(_0{}, _0{}, k)) < params.head_dim_v;
  }

  Tensor cK = make_identity_tensor(select<1, 2>(TileShape_MNK{}));
  Tensor tKcK = gmem_thr.partition_S(cK);
  Tensor t0KcK = gmem_thr0.partition_S(cK);
  Tensor tKpK = make_tensor<bool>(make_shape(size<2>(tKsK_g)));
  #pragma unroll
  for (int k = 0; k < size(tKpK); ++k) {
    tKpK(k) = get<1>(tKcK(_0{}, _0{}, k)) < params.head_dim;
  }

  Tensor cV = make_identity_tensor(select<1, 2>(TileShape_MNKV{}));
  Tensor tVcV = gmem_thr.partition_S(cV);
  Tensor t0VcV = gmem_thr0.partition_S(cV);
  Tensor tVpV = make_tensor<bool>(make_shape(size<2>(tVsV_g)));
  #pragma unroll
  for (int k = 0; k < size(tVpV); ++k) {
    tVpV(k) = get<1>(tVcV(_0{}, _0{}, k)) < params.head_dim_v;
  }

  // ── MMA fragments ────────────────────────────────────────────────────────
  TiledMma tiled_mma;
  auto thr_mma = tiled_mma.get_slice(thread_idx);
  Tensor tSrS = partition_fragment_C(tiled_mma, select<0, 1>(TileShape_MNK{}));
  Tensor tdPrdP = partition_fragment_C(tiled_mma, select<0, 1>(TileShape_MNK{}));
  Tensor tQr_dQ = partition_fragment_C(tiled_mma, select<0, 2>(TileShape_MNK{}));
  Tensor tSrQ = thr_mma.partition_fragment_A(sQ);
  Tensor tSrK = thr_mma.partition_fragment_B(sK(_, _, _0{}));
  Tensor tdPrdO = thr_mma.partition_fragment_A(sdO);
  Tensor tdPrV = thr_mma.partition_fragment_B(sV(_, _, _0{}));
  Tensor tQr_dS = thr_mma.partition_fragment_A(sdS);
  Tensor tQr_Kt = thr_mma.partition_fragment_B(sKt(_, _, _0{}));

  // ── Smem -> MMA copy atoms ───────────────────────────────────────────────
  auto smem_tiled_copy_Q = make_tiled_copy_A(SmemCopyAtom{}, tiled_mma);
  auto smem_thr_copy_Q = smem_tiled_copy_Q.get_thread_slice(thread_idx);
  auto smem_tiled_copy_K = make_tiled_copy_B(SmemCopyAtom{}, tiled_mma);
  auto smem_thr_copy_K = smem_tiled_copy_K.get_thread_slice(thread_idx);
  Tensor tSsQ = smem_thr_copy_Q.partition_S(sQ);
  Tensor tdPsdO = smem_thr_copy_Q.partition_S(sdO);
  Tensor tKsK = smem_thr_copy_K.partition_S(sK);
  Tensor tdPsV = smem_thr_copy_K.partition_S(sV);

  auto smem_tiled_copy_dS = make_tiled_copy_A(SmemCopyAtom{}, tiled_mma);
  auto smem_thr_copy_dS = smem_tiled_copy_dS.get_thread_slice(thread_idx);
  Tensor tdQsdS = smem_thr_copy_dS.partition_S(sdS);
  auto smem_tiled_copy_Kt = make_tiled_copy_B(SmemCopyAtomTransposed{}, tiled_mma);
  auto smem_thr_copy_Kt = smem_tiled_copy_Kt.get_thread_slice(thread_idx);
  Tensor tdQsKt = smem_thr_copy_Kt.partition_S(sKt);

  auto r2s_tiled_copy = make_tiled_copy_C(R2SCopyAtom{}, tiled_mma);
  auto r2s_thr_copy = r2s_tiled_copy.get_thread_slice(thread_idx);
  Tensor tdSsdS = r2s_thr_copy.partition_D(sdS);

  // ── Load Q and dO once ───────────────────────────────────────────────────
  int const q_row_limit = seqlen_q - m_block * kBlockM - int(get<0>(tQcQ(_0{}, _0{}, _0{})));
  copy<false, false, true, true>(gmem_tiled_copy, tQgQ, tQsQ_g, t0QcQ, tQpQ, q_row_limit);
  copy<false, false, true, true>(gmem_tiled_copy, tdOgdO, tdOsdO_g, t0OcO, tOpdO, q_row_limit);
  cute::cp_async_fence();
  cp_async_wait<0>();
  __syncthreads();

  Tensor cS = make_identity_tensor(Shape<Int<kBlockM>, Int<kBlockN>>{});
  Tensor tScS = thr_mma.partition_C(cS);
  Tensor tScS_rowcol = make_tensor(tScS.data(), convert_layout_acc_rowcol(tScS.layout()));
  Tensor tSrS_rowcol = make_tensor(tSrS.data(), convert_layout_acc_rowcol(tSrS.layout()));
  Tensor tdP_rowcol = make_tensor(tdPrdP.data(), convert_layout_acc_rowcol(tdPrdP.layout()));

  int const num_n_blocks = (seqlen_k + kBlockN - 1) / kBlockN;
  int const causal_offset = (params.custom_mask_type == 2) ? (seqlen_k - seqlen_q) : 0;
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

  clear(tQr_dQ);

  auto load_kv_block = [&](int const nb, int const stage) {
    int const kv_row_limit =
        seqlen_k - nb * kBlockN - int(get<0>(tKcK(_0{}, _0{}, _0{})));
    auto sK_dst = tKsK_g(_, _, _, stage);
    auto sV_dst = tVsV_g(_, _, _, stage);
    copy<false, false, true, true>(
        gmem_tiled_copy, tKgK(_, _, _, nb), sK_dst,
        t0KcK, tKpK, kv_row_limit);
    copy<false, false, true, true>(
        gmem_tiled_copy, tVgV(_, _, _, nb), sV_dst,
        t0VcV, tVpV, kv_row_limit);
    cute::cp_async_fence();
  };
  if constexpr (kStages > 1) {
    if (n_block_start < n_block_end) {
      load_kv_block(n_block_start, 0);
    }
  }

  for (int n_block = n_block_start; n_block < n_block_end; ++n_block) {
    int const offset = n_block - n_block_start;
    int const cur_stage = (kStages > 1) ? (offset % kStages) : 0;
    int const next_stage = (kStages > 1) ? ((offset + 1) % kStages) : 0;
    if constexpr (kStages == 1) {
      load_kv_block(n_block, 0);
      cp_async_wait<0>();
    } else {
      if (n_block + 1 < n_block_end) {
        load_kv_block(n_block + 1, next_stage);
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
    }
    __syncthreads();

    // S = Q @ K^T
    clear(tSrS);
    gemm_sm80<false, false, false>(
        tSrS, tSrQ, tSrK, tSsQ, tKsK(_, _, _, cur_stage), tiled_mma,
        smem_tiled_copy_Q, smem_tiled_copy_K, smem_thr_copy_Q, smem_thr_copy_K, nullptr);

    // P = exp(scale * S + bias - lse), masked to 0.
    #pragma unroll
    for (int mi = 0; mi < size<0>(tSrS_rowcol); ++mi) {
      int const row = row_base + int(get<0>(tScS_rowcol(mi, _0{})));
      bool const row_valid = row < seqlen_q;
      float const lse_log2 = row_valid ? (lse_base[row] * kFmhaLog2e) : 0.f;
      #pragma unroll
      for (int ni = 0; ni < size<1>(tSrS_rowcol); ++ni) {
        int const col = n_block * kBlockN + int(get<1>(tScS_rowcol(mi, ni)));
        bool valid = row_valid && (col < seqlen_k);
        float val = tSrS_rowcol(mi, ni) * params.softmax_scale_log2;
        if (valid) {
          if (bias_base != nullptr) {
            val += float(bias_base[int64_t(row) * params.bias_strideM + col]) * kFmhaLog2e;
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
        tSrS_rowcol(mi, ni) = valid ? exp2f(val - lse_log2) : 0.f;
      }
    }

    // dP = dO @ V^T
    clear(tdPrdP);
    gemm_sm80<false, false, false>(
        tdPrdP, tdPrdO, tdPrV, tdPsdO, tdPsV(_, _, _, cur_stage), tiled_mma,
        smem_tiled_copy_Q, smem_tiled_copy_K, smem_thr_copy_Q, smem_thr_copy_K, nullptr);

    // dS = P * (Z * dP - delta); also emits grad_bias = dS (unscaled).
    #pragma unroll
    for (int mi = 0; mi < size<0>(tdP_rowcol); ++mi) {
      int const row = row_base + int(get<0>(tScS_rowcol(mi, _0{})));
      float const delta_row = (row < seqlen_q) ? delta_base[row] : 0.f;
      #pragma unroll
      for (int ni = 0; ni < size<1>(tdP_rowcol); ++ni) {
        int const col = n_block * kBlockN + int(get<1>(tScS_rowcol(mi, ni)));
        float z = 1.f;
        if (params.use_dropout) {
          z = fmha_dropout_z(
              rng_seed, dropout_offset_bh, row, col, params.seqlen_k,
              params.dropout_prob, params.dropout_scale);
        }
        float const p_val = tSrS_rowcol(mi, ni);
        float const ds = p_val * (z * tdP_rowcol(mi, ni) - delta_row);
        tdP_rowcol(mi, ni) = ds;
        if (grad_bias_base != nullptr && row < seqlen_q && col < seqlen_k) {
          grad_bias_base[int64_t(row) * params.gb_strideM + col] = Element(ds);
        }
      }
    }

    // Stage dS to shared memory (dS is not scaled; scale is applied to dQ).
    Tensor rdS = make_tensor_like<Element>(tdPrdP);
    convert_type_out(tdPrdP, rdS);
    Tensor tdSadS = r2s_thr_copy.retile_S(rdS);
    cute::copy(r2s_tiled_copy, tdSadS, tdSsdS);
    __syncthreads();

    // dQ += dS @ K
    gemm_sm80<false, false, false>(
        tQr_dQ, tQr_dS, tQr_Kt, tdQsdS, tdQsKt(_, _, _, cur_stage), tiled_mma,
        smem_tiled_copy_dS, smem_tiled_copy_Kt, smem_thr_copy_dS, smem_thr_copy_Kt, nullptr);
    __syncthreads();
  }

  // ── Epilogue: dQ = (accumulated dS @ K) * softmax_scale ──────────────────
  fmha_bwd_epilogue_store<Element, kBlockM, kHeadDim>(
      tQr_dQ, thread_idx, tiled_mma, dq_base, params.dq_strideM,
      row_base, seqlen_q, params.head_dim, params.softmax_scale);
#else
  // No kernel body is compiled for this __HGGC_ARCH__ and the host launchers
  // report success: trap instead of returning with the gradients unwritten.
  (void)params; (void)smem_raw;
  __trap();
#endif
}

template <typename Traits>
CUTLASS_DEVICE void fmha_bwd_dkv_device(FmhaBwdParams const& params, char* smem_raw) {
#if defined(__HGGC_ARCH__) && (__HGGC_ARCH__ == 100 || __HGGC_ARCH__ == 150 || __HGGC_ARCH__ == 170)
  using Element = typename Traits::Element;
  using TiledMma = typename Traits::TiledMma;
  using TensorStorage = typename Traits::TensorStorageDKV;
  using TileShape_MNK = typename Traits::TileShape_MNK;
  using TileShape_MNKV = typename Traits::TileShape_MNKV;
  using SmemLayoutQStaged = typename Traits::SmemLayoutQStaged;
  using SmemLayoutdOStaged = typename Traits::SmemLayoutdOStaged;
  using SmemLayoutK = typename Traits::SmemLayoutK;
  using SmemLayoutV = typename Traits::SmemLayoutV;
  using SmemLayoutQtStaged = typename Traits::SmemLayoutQtStaged;
  using SmemLayoutdOtStaged = typename Traits::SmemLayoutdOtStaged;
  using SmemLayoutPdS = typename Traits::SmemLayoutPdS;
  using SmemLayoutPdSt = typename Traits::SmemLayoutPdSt;
  using SmemCopyAtom = typename Traits::SmemCopyAtom;
  using SmemCopyAtomTransposed = typename Traits::SmemCopyAtomTransposed;
  using R2SCopyAtom = typename Traits::R2SCopyAtom;
  using GmemTiledCopyQKV = typename Traits::GmemTiledCopyQKV;

  static constexpr int kBlockM = Traits::kBlockM;
  static constexpr int kBlockN = Traits::kBlockN;
  static constexpr int kStages = Traits::kStages;
  static constexpr int kHeadDim = Traits::kHeadDim;
  static constexpr int kHeadDimV = Traits::kHeadDimV;
  static constexpr int NumMmaThreads = Traits::NumMmaThreads;

  TensorStorage& shared_storage = *reinterpret_cast<TensorStorage*>(smem_raw);

  int const thread_idx = threadIdx.x;
  int const n_block = blockIdx.x;
  int const bidh = blockIdx.y;
  int const bidb = blockIdx.z;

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
  int const row_base_k = n_block * kBlockN;
  if (row_base_k >= seqlen_k) {
    return;
  }

  uint64_t rng_seed = params.rng_seed;
  uint64_t rng_offset = params.rng_offset;
  if (params.use_dropout && params.rng_captured) {
    rng_seed = static_cast<uint64_t>(*params.rng_seed_in);
    rng_offset = static_cast<uint64_t>(*params.rng_offset_in) +
        params.rng_offset_intragraph;
  }
  uint64_t const dropout_offset_bh = rng_offset +
      (uint64_t(int64_t(bidb)) * uint64_t(params.num_heads) +
       uint64_t(int64_t(bidh))) *
          uint64_t(params.seqlen_q) * uint64_t(params.seqlen_k);

  auto batch_row_off = [&](int64_t strideB, int64_t strideM, int start) -> int64_t {
    return is_varlen ? (int64_t(start) * strideM) : (int64_t(bidb) * strideB);
  };

  Element const* q_base = reinterpret_cast<Element const*>(params.q_ptr) +
      batch_row_off(params.q_strideB, params.q_strideM, q_start) +
      int64_t(bidh) * params.q_strideH;
  Element const* k_base = reinterpret_cast<Element const*>(params.k_ptr) +
      batch_row_off(params.k_strideB, params.k_strideM, k_start) +
      int64_t(bidh) * params.k_strideH;
  Element const* v_base = reinterpret_cast<Element const*>(params.v_ptr) +
      batch_row_off(params.v_strideB, params.v_strideM, k_start) +
      int64_t(bidh) * params.v_strideH;
  Element const* do_base = reinterpret_cast<Element const*>(params.do_ptr) +
      batch_row_off(params.do_strideB, params.do_strideM, q_start) +
      int64_t(bidh) * params.do_strideH;
  Element* dk_base = reinterpret_cast<Element*>(params.dk_ptr) +
      batch_row_off(params.dk_strideB, params.dk_strideM, k_start) +
      int64_t(bidh) * params.dk_strideH;
  Element* dv_base = reinterpret_cast<Element*>(params.dv_ptr) +
      batch_row_off(params.dv_strideB, params.dv_strideM, k_start) +
      int64_t(bidh) * params.dv_strideH;

  float const* lse_base = params.lse_ptr +
      int64_t(bidb) * params.lse_strideB + int64_t(bidh) * params.lse_strideH;
  float const* delta_base = params.delta_ptr +
      int64_t(bidb) * params.delta_strideB + int64_t(bidh) * params.delta_strideH;
  Element const* bias_base = nullptr;
  if (params.bias_ptr != nullptr) {
    bias_base = reinterpret_cast<Element const*>(params.bias_ptr) +
        int64_t(bidb) * params.bias_strideB + int64_t(bidh) * params.bias_strideH;
  }

  // ── Shared memory tensors ────────────────────────────────────────────────
  Tensor sQ = make_tensor(make_smem_ptr(shared_storage.smem_q.data()), SmemLayoutQStaged{});
  Tensor sdO = make_tensor(make_smem_ptr(shared_storage.smem_do.data()), SmemLayoutdOStaged{});
  Tensor sK = make_tensor(make_smem_ptr(shared_storage.smem_k.data()), SmemLayoutK{});
  Tensor sV = make_tensor(make_smem_ptr(shared_storage.smem_v.data()), SmemLayoutV{});
  Tensor sQt = make_tensor(make_smem_ptr(shared_storage.smem_q.data()), SmemLayoutQtStaged{});
  Tensor sdOt = make_tensor(make_smem_ptr(shared_storage.smem_do.data()), SmemLayoutdOtStaged{});
  Tensor sP = make_tensor(make_smem_ptr(shared_storage.smem_p.data()), SmemLayoutPdS{});
  Tensor sPt = make_tensor(make_smem_ptr(shared_storage.smem_p.data()), SmemLayoutPdSt{});
  Tensor sdS = make_tensor(make_smem_ptr(shared_storage.smem_ds.data()), SmemLayoutPdS{});
  Tensor sdSt = make_tensor(make_smem_ptr(shared_storage.smem_ds.data()), SmemLayoutPdSt{});

  // ── Global memory tensors ────────────────────────────────────────────────
  Tensor mQ = make_tensor(
      make_gmem_ptr(q_base),
      make_shape(seqlen_q, params.head_dim),
      make_stride(params.q_strideM, _1{}));
  Tensor mdO = make_tensor(
      make_gmem_ptr(do_base),
      make_shape(seqlen_q, params.head_dim_v),
      make_stride(params.do_strideM, _1{}));
  Tensor mK = make_tensor(
      make_gmem_ptr(k_base),
      make_shape(seqlen_k, params.head_dim),
      make_stride(params.k_strideM, _1{}));
  Tensor mV = make_tensor(
      make_gmem_ptr(v_base),
      make_shape(seqlen_k, params.head_dim_v),
      make_stride(params.v_strideM, _1{}));

  Tensor gQ = local_tile(
      mQ, select<0, 2>(TileShape_MNK{}), make_coord(_, _0{}));  // (M, K, _)
  Tensor gdO = local_tile(
      mdO, select<0, 2>(TileShape_MNKV{}), make_coord(_, _0{}));  // (M, Kv, _)
  Tensor gK = local_tile(
      mK, select<1, 2>(TileShape_MNK{}), make_coord(n_block, _0{}));  // (N, K)
  Tensor gV = local_tile(
      mV, select<1, 2>(TileShape_MNKV{}), make_coord(n_block, _0{}));  // (N, Kv)

  // ── Gmem tiled copy + predicates ─────────────────────────────────────────
  GmemTiledCopyQKV gmem_tiled_copy;
  auto gmem_thr = gmem_tiled_copy.get_thread_slice(thread_idx);
  auto gmem_thr0 = gmem_tiled_copy.get_thread_slice(_0{});

  Tensor tQgQ = gmem_thr.partition_S(gQ);  // (CPY, M, K, mblocks)
  Tensor tQsQ_g = gmem_thr.partition_D(sQ);
  Tensor tdOgdO = gmem_thr.partition_S(gdO);
  Tensor tdOsdO_g = gmem_thr.partition_D(sdO);
  Tensor tKgK = gmem_thr.partition_S(gK);
  Tensor tKsK_g = gmem_thr.partition_D(sK);
  Tensor tVgV = gmem_thr.partition_S(gV);
  Tensor tVsV_g = gmem_thr.partition_D(sV);

  Tensor cQ = make_identity_tensor(select<0, 2>(TileShape_MNK{}));
  Tensor tQcQ = gmem_thr.partition_S(cQ);
  Tensor t0QcQ = gmem_thr0.partition_S(cQ);
  Tensor tQpQ = make_tensor<bool>(make_shape(size<2>(tQsQ_g)));
  #pragma unroll
  for (int k = 0; k < size(tQpQ); ++k) {
    tQpQ(k) = get<1>(tQcQ(_0{}, _0{}, k)) < params.head_dim;
  }

  Tensor cO = make_identity_tensor(select<0, 2>(TileShape_MNKV{}));
  Tensor tOcO = gmem_thr.partition_S(cO);
  Tensor t0OcO = gmem_thr0.partition_S(cO);
  Tensor tOpdO = make_tensor<bool>(make_shape(size<2>(tdOsdO_g)));
  #pragma unroll
  for (int k = 0; k < size(tOpdO); ++k) {
    tOpdO(k) = get<1>(tOcO(_0{}, _0{}, k)) < params.head_dim_v;
  }

  Tensor cK = make_identity_tensor(select<1, 2>(TileShape_MNK{}));
  Tensor tKcK = gmem_thr.partition_S(cK);
  Tensor t0KcK = gmem_thr0.partition_S(cK);
  Tensor tKpK = make_tensor<bool>(make_shape(size<2>(tKsK_g)));
  #pragma unroll
  for (int k = 0; k < size(tKpK); ++k) {
    tKpK(k) = get<1>(tKcK(_0{}, _0{}, k)) < params.head_dim;
  }

  Tensor cV = make_identity_tensor(select<1, 2>(TileShape_MNKV{}));
  Tensor tVcV = gmem_thr.partition_S(cV);
  Tensor t0VcV = gmem_thr0.partition_S(cV);
  Tensor tVpV = make_tensor<bool>(make_shape(size<2>(tVsV_g)));
  #pragma unroll
  for (int k = 0; k < size(tVpV); ++k) {
    tVpV(k) = get<1>(tVcV(_0{}, _0{}, k)) < params.head_dim_v;
  }

  // ── MMA fragments ────────────────────────────────────────────────────────
  TiledMma tiled_mma;
  auto thr_mma = tiled_mma.get_slice(thread_idx);
  Tensor tSrS = partition_fragment_C(tiled_mma, select<0, 1>(TileShape_MNK{}));
  Tensor tdPrdP = partition_fragment_C(tiled_mma, select<0, 1>(TileShape_MNK{}));
  Tensor tdKrdK = partition_fragment_C(tiled_mma, select<1, 2>(TileShape_MNK{}));
  Tensor tdVrdV = partition_fragment_C(tiled_mma, select<1, 2>(TileShape_MNKV{}));
  Tensor tSrQ = thr_mma.partition_fragment_A(sQ(_, _, _0{}));
  Tensor tSrK = thr_mma.partition_fragment_B(sK);
  Tensor tdPrdO = thr_mma.partition_fragment_A(sdO(_, _, _0{}));
  Tensor tdPrV = thr_mma.partition_fragment_B(sV);
  Tensor tdVrP = thr_mma.partition_fragment_A(sPt);
  Tensor tdVrdO = thr_mma.partition_fragment_B(sdOt(_, _, _0{}));
  Tensor tdKrdS = thr_mma.partition_fragment_A(sdSt);
  Tensor tdKrQ = thr_mma.partition_fragment_B(sQt(_, _, _0{}));

  // ── Smem -> MMA copy atoms ───────────────────────────────────────────────
  auto smem_tiled_copy_Q = make_tiled_copy_A(SmemCopyAtom{}, tiled_mma);
  auto smem_thr_copy_Q = smem_tiled_copy_Q.get_thread_slice(thread_idx);
  auto smem_tiled_copy_K = make_tiled_copy_B(SmemCopyAtom{}, tiled_mma);
  auto smem_thr_copy_K = smem_tiled_copy_K.get_thread_slice(thread_idx);
  Tensor tSsQ = smem_thr_copy_Q.partition_S(sQ);
  Tensor tdPsdO = smem_thr_copy_Q.partition_S(sdO);
  Tensor tKsK = smem_thr_copy_K.partition_S(sK);
  Tensor tdPsV = smem_thr_copy_K.partition_S(sV);

  auto smem_tiled_copy_PdSt = make_tiled_copy_A(SmemCopyAtomTransposed{}, tiled_mma);
  auto smem_thr_copy_PdSt = smem_tiled_copy_PdSt.get_thread_slice(thread_idx);
  Tensor tdVsPt = smem_thr_copy_PdSt.partition_S(sPt);
  Tensor tdKsdSt = smem_thr_copy_PdSt.partition_S(sdSt);
  auto smem_tiled_copy_QdOt = make_tiled_copy_B(SmemCopyAtomTransposed{}, tiled_mma);
  auto smem_thr_copy_QdOt = smem_tiled_copy_QdOt.get_thread_slice(thread_idx);
  Tensor tdVsdOt = smem_thr_copy_QdOt.partition_S(sdOt);
  Tensor tdKsQt = smem_thr_copy_QdOt.partition_S(sQt);

  auto r2s_tiled_copy = make_tiled_copy_C(R2SCopyAtom{}, tiled_mma);
  auto r2s_thr_copy = r2s_tiled_copy.get_thread_slice(thread_idx);
  Tensor tPsP = r2s_thr_copy.partition_D(sP);
  Tensor tdSsdS = r2s_thr_copy.partition_D(sdS);

  // ── Load K and V once ────────────────────────────────────────────────────
  int const kv_row_limit =
      seqlen_k - n_block * kBlockN - int(get<0>(tKcK(_0{}, _0{}, _0{})));
  copy<false, false, true, true>(gmem_tiled_copy, tKgK, tKsK_g, t0KcK, tKpK, kv_row_limit);
  copy<false, false, true, true>(gmem_tiled_copy, tVgV, tVsV_g, t0VcV, tVpV, kv_row_limit);
  cute::cp_async_fence();
  cp_async_wait<0>();
  __syncthreads();

  Tensor cS = make_identity_tensor(Shape<Int<kBlockM>, Int<kBlockN>>{});
  Tensor tScS = thr_mma.partition_C(cS);
  Tensor tScS_rowcol = make_tensor(tScS.data(), convert_layout_acc_rowcol(tScS.layout()));
  Tensor tSrS_rowcol = make_tensor(tSrS.data(), convert_layout_acc_rowcol(tSrS.layout()));
  Tensor tdP_rowcol = make_tensor(tdPrdP.data(), convert_layout_acc_rowcol(tdPrdP.layout()));

  int const num_m_blocks = (seqlen_q + kBlockM - 1) / kBlockM;
  int const causal_offset = (params.custom_mask_type == 2) ? (seqlen_k - seqlen_q) : 0;
  bool const has_causal =
      (params.custom_mask_type == 1 || params.custom_mask_type == 2);
  int const col_base = n_block * kBlockN;
  int const col_last = min(col_base + kBlockN - 1, seqlen_k - 1);
  int m_block_end = num_m_blocks;
  if (params.window_size_left > 0) {
    // Valid rows must satisfy row < col + window - causal_offset for some col.
    int const row_hi =
        col_last + params.window_size_left - causal_offset - 1;
    m_block_end = (row_hi < 0)
        ? 0
        : min(num_m_blocks, row_hi / kBlockM + 1);
  }
  int m_block_start = 0;
  if (has_causal) {
    // Valid rows must satisfy row >= col - causal_offset for some col.
    int const row_lo = col_base - causal_offset;
    if (row_lo > 0) {
      m_block_start = min(m_block_end, row_lo / kBlockM);
    }
  }

  clear(tdKrdK);
  clear(tdVrdV);

  auto load_qdo_block = [&](int const mb, int const stage) {
    int const q_row_limit =
        seqlen_q - mb * kBlockM - int(get<0>(tQcQ(_0{}, _0{}, _0{})));
    auto sQ_dst = tQsQ_g(_, _, _, stage);
    auto sdO_dst = tdOsdO_g(_, _, _, stage);
    copy<false, false, true, true>(
        gmem_tiled_copy, tQgQ(_, _, _, mb), sQ_dst,
        t0QcQ, tQpQ, q_row_limit);
    copy<false, false, true, true>(
        gmem_tiled_copy, tdOgdO(_, _, _, mb), sdO_dst,
        t0OcO, tOpdO, q_row_limit);
    cute::cp_async_fence();
  };
  if constexpr (kStages > 1) {
    if (m_block_start < m_block_end) {
      load_qdo_block(m_block_start, 0);
    }
  }

  for (int m_block = m_block_start; m_block < m_block_end; ++m_block) {
    int const offset = m_block - m_block_start;
    int const cur_stage = (kStages > 1) ? (offset % kStages) : 0;
    int const next_stage = (kStages > 1) ? ((offset + 1) % kStages) : 0;
    if constexpr (kStages == 1) {
      load_qdo_block(m_block, 0);
      cp_async_wait<0>();
    } else {
      if (m_block + 1 < m_block_end) {
        load_qdo_block(m_block + 1, next_stage);
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
    }
    __syncthreads();

    // S = Q @ K^T
    clear(tSrS);
    gemm_sm80<false, false, false>(
        tSrS, tSrQ, tSrK, tSsQ(_, _, _, cur_stage), tKsK, tiled_mma,
        smem_tiled_copy_Q, smem_tiled_copy_K, smem_thr_copy_Q, smem_thr_copy_K, nullptr);

    // P = exp(scale * S + bias - lse), masked to 0.
    #pragma unroll
    for (int mi = 0; mi < size<0>(tSrS_rowcol); ++mi) {
      int const row = m_block * kBlockM + int(get<0>(tScS_rowcol(mi, _0{})));
      bool const row_valid = row < seqlen_q;
      float const lse_log2 = row_valid ? (lse_base[row] * kFmhaLog2e) : 0.f;
      #pragma unroll
      for (int ni = 0; ni < size<1>(tSrS_rowcol); ++ni) {
        int const col = row_base_k + int(get<1>(tScS_rowcol(mi, ni)));
        bool valid = row_valid && (col < seqlen_k);
        float val = tSrS_rowcol(mi, ni) * params.softmax_scale_log2;
        if (valid) {
          if (bias_base != nullptr) {
            val += float(bias_base[int64_t(row) * params.bias_strideM + col]) * kFmhaLog2e;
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
        tSrS_rowcol(mi, ni) = valid ? exp2f(val - lse_log2) : 0.f;
      }
    }

    // dP = dO @ V^T
    clear(tdPrdP);
    gemm_sm80<false, false, false>(
        tdPrdP, tdPrdO, tdPrV, tdPsdO(_, _, _, cur_stage), tdPsV, tiled_mma,
        smem_tiled_copy_Q, smem_tiled_copy_K, smem_thr_copy_Q, smem_thr_copy_K, nullptr);

    // dS = P * (Z * dP - delta); p_val is replaced by P*Z for dV = (P*Z)^T dO.
    #pragma unroll
    for (int mi = 0; mi < size<0>(tdP_rowcol); ++mi) {
      int const row = m_block * kBlockM + int(get<0>(tScS_rowcol(mi, _0{})));
      float const delta_row = (row < seqlen_q) ? delta_base[row] : 0.f;
      #pragma unroll
      for (int ni = 0; ni < size<1>(tdP_rowcol); ++ni) {
        int const col = row_base_k + int(get<1>(tScS_rowcol(mi, ni)));
        float z = 1.f;
        if (params.use_dropout) {
          z = fmha_dropout_z(
              rng_seed, dropout_offset_bh, row, col, params.seqlen_k,
              params.dropout_prob, params.dropout_scale);
        }
        float const p_val = tSrS_rowcol(mi, ni);
        tdP_rowcol(mi, ni) = p_val * (z * tdP_rowcol(mi, ni) - delta_row);
        tSrS_rowcol(mi, ni) = p_val * z;
      }
    }

    // Stage P and dS to shared memory (in their transposed views for dKV).
    Tensor rP = make_tensor_like<Element>(tSrS);
    convert_type_out(tSrS, rP);
    Tensor tPaP = r2s_thr_copy.retile_S(rP);
    cute::copy(r2s_tiled_copy, tPaP, tPsP);

    Tensor rdS = make_tensor_like<Element>(tdPrdP);
    convert_type_out(tdPrdP, rdS);
    Tensor tdSadS = r2s_thr_copy.retile_S(rdS);
    cute::copy(r2s_tiled_copy, tdSadS, tdSsdS);
    __syncthreads();

    // dV += P^T @ dO
    gemm_sm80<false, false, false>(
        tdVrdV, tdVrP, tdVrdO, tdVsPt, tdVsdOt(_, _, _, cur_stage), tiled_mma,
        smem_tiled_copy_PdSt, smem_tiled_copy_QdOt, smem_thr_copy_PdSt, smem_thr_copy_QdOt, nullptr);
    // dK += dS^T @ Q
    gemm_sm80<false, false, false>(
        tdKrdK, tdKrdS, tdKrQ, tdKsdSt, tdKsQt(_, _, _, cur_stage), tiled_mma,
        smem_tiled_copy_PdSt, smem_tiled_copy_QdOt, smem_thr_copy_PdSt, smem_thr_copy_QdOt, nullptr);
    __syncthreads();
  }

  // ── Epilogue: dK *= softmax_scale, dV unscaled ───────────────────────────
  fmha_bwd_epilogue_store<Element, kBlockN, kHeadDim>(
      tdKrdK, thread_idx, tiled_mma, dk_base, params.dk_strideM,
      row_base_k, seqlen_k, params.head_dim, params.softmax_scale);
  fmha_bwd_epilogue_store<Element, kBlockN, kHeadDimV>(
      tdVrdV, thread_idx, tiled_mma, dv_base, params.dv_strideM,
      row_base_k, seqlen_k, params.head_dim_v, 1.f);
#else
  // No kernel body is compiled for this __HGGC_ARCH__ and the host launchers
  // report success: trap instead of returning with the gradients unwritten.
  (void)params; (void)smem_raw;
  __trap();
#endif
}

}  // namespace mem_eff_cutlass3
