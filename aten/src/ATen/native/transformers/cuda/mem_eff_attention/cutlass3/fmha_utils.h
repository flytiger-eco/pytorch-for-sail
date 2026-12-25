// Common device utilities for the CUTLASS 3-style PPU mem_eff_attention
// kernels. Adapted from flex-flash-attention hopper/utils.h (PPU SM80 path).
#pragma once

#include <cmath>
#include <cstdint>
#include <type_traits>

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <vector_types.h>

#include <cute/tensor.hpp>
#include <cute/arch/copy_ppu.hpp>
#include <cute/atom/copy_traits_ppu.hpp>
#include <cute/atom/mma_traits_ppu0010.hpp>
#include <cute/ppu_tensor_mix.hpp>

#include <cutlass/array.h>
#include <cutlass/cutlass.h>
#include <cutlass/numeric_conversion.h>
#include <cutlass/numeric_types.h>

#include "fmha_acc_vreg_fraga.h"

namespace mem_eff_cutlass3 {

using namespace cute;

////////////////////////////////////////////////////////////////////////////////////////////////////

template <typename T>
struct MaxOp {
  __device__ __forceinline__ T operator()(T const& x, T const& y) {
    return x > y ? x : y;
  }
};

template <>
struct MaxOp<float> {
  __device__ __forceinline__ float operator()(float const& x, float const& y) {
    return max(x, y);
  }
};

////////////////////////////////////////////////////////////////////////////////////////////////////

template <typename T>
struct SumOp {
  __device__ __forceinline__ T operator()(T const& x, T const& y) {
    return x + y;
  }
};

////////////////////////////////////////////////////////////////////////////////////////////////////

template <int THREADS>
struct Allreduce {
  static_assert(THREADS == 32 || THREADS == 16 || THREADS == 8 || THREADS == 4);
  template <typename T, typename Operator>
  static __device__ __forceinline__ T run(T x, Operator& op) {
    constexpr int OFFSET = THREADS / 2;
    x = op(x, __shfl_xor_sync(uint32_t(-1), x, OFFSET));
    return Allreduce<OFFSET>::run(x, op);
  }
};

template <>
struct Allreduce<2> {
  template <typename T, typename Operator>
  static __device__ __forceinline__ T run(T x, Operator& op) {
    x = op(x, __shfl_xor_sync(uint32_t(-1), x, 1));
    return x;
  }
};

////////////////////////////////////////////////////////////////////////////////////////////////////

// Convert acc layout from PPU0010 MMA layout (size<0> == 8), the PPU0015/SM90
// layout (rank<0> == 3) or the arch 170 m16n8 atom layout (size<0> == 4,
// rank<0> == 2) to (nrow, ncol).
template <bool Transposed = false, typename Layout0>
CUTLASS_DEVICE auto convert_layout_acc_rowcol(Layout0 acc_layout) {
  if constexpr (decltype(rank<0>(acc_layout))::value == 3) {  // PPU0015 / SM90
    static_assert(decltype(size<0, 0>(acc_layout))::value == 2);
    static_assert(decltype(size<0, 1>(acc_layout))::value == 2);
    static_assert(decltype(rank(acc_layout))::value == 3);
    auto l = acc_layout;
    if constexpr (!Transposed) {
      return make_layout(make_layout(get<0, 1>(l), get<1>(l)),
                         make_layout(get<0, 0>(l), get<0, 2>(l), get<2>(l)));
    } else {
      return make_layout(make_layout(get<0, 0>(l), get<0, 2>(l), get<2>(l)),
                         make_layout(get<0, 1>(l), get<1>(l)));
    }
  } else if constexpr (decltype(size<0>(acc_layout))::value == 4) {  // arch 170, m16n8 atom
    // Ported from flex-flash-attention hopper/utils.h (arch > 150 branch).
    static_assert(decltype(rank(acc_layout))::value == 3);
    auto l = logical_divide(acc_layout, Shape<_2>{});  // ((2, 2), MMA_M, MMA_N)
    if constexpr (!Transposed) {
      return make_layout(make_layout(get<0, 1>(l), get<1>(l)),
                         make_layout(get<0, 0>(l), get<2>(l)));
    } else {
      return make_layout(make_layout(get<0, 0>(l), get<2>(l)),
                         make_layout(get<0, 1>(l), get<1>(l)));
    }
  } else {  // PPU0010
    static_assert(decltype(size<0>(acc_layout))::value == 8);
    static_assert(decltype(rank(acc_layout))::value == 3);
    auto l = logical_divide(acc_layout, Shape<_4>{});  // ((2, 4), MMA_M, MMA_N)
    if constexpr (!Transposed) {
      return make_layout(make_layout(get<0, 1>(l), get<1>(l)),
                         make_layout(get<0, 0>(l), get<2>(l)));
    } else {
      return make_layout(make_layout(get<0, 0>(l), get<2>(l)),
                         make_layout(get<0, 1>(l), get<1>(l)));
    }
  }
}

////////////////////////////////////////////////////////////////////////////////////////////////////

// Reinterpret the fp32 accumulator fragment as the A-operand registers of the
// PV gemm, so the softmax probabilities feed the PV gemm from registers.
// Two accumulator layouts are handled:
//  - rank<0> == 3 (PPU0015 16x16x16 atom): the fp32 accumulator layout already
//    equals the 16-bit A layout, only the type is converted.
//  - size<0> == 4 (arch 170 m16n8x16 atom): converted to the ((4, 2), MMA_M,
//    MMA_N / 2) A layout, ported from flex-flash-attention hopper/utils.h
//    convert_layout_acc_Aregs (arch > 150 branch).
// PPU0010 keeps the identity-MMA conversion in convert_acc.
template <typename TiledMma, typename Layout0>
CUTLASS_DEVICE auto convert_layout_acc_Aregs(Layout0 acc_layout) {
  static_assert(sizeof(typename TiledMma::ValTypeA) == 2, "Only 16-bit A operands are supported");
  if constexpr (decltype(rank<0>(acc_layout))::value == 3) {  // PPU0015 16x16x16
    static_assert(decltype(size<0, 0>(acc_layout))::value == 2);
    static_assert(decltype(size<0, 1>(acc_layout))::value == 2);
    static_assert(decltype(rank(acc_layout))::value == 3);
    auto l = logical_divide(get<0, 2>(acc_layout), Tile<_2>{});  // ((2, N / 16))
    return make_layout(make_layout(get<0, 0>(acc_layout), get<0, 1>(acc_layout), get<0, 0>(l)),
                      get<1>(acc_layout),
                      coalesce(make_layout(get<0, 1>(l), get<2>(acc_layout))));
  } else {  // arch 170, 16x8x16 atom
    using X = Underscore;
    static_assert(decltype(size<0>(acc_layout))::value == 4);
    static_assert(decltype(rank(acc_layout))::value == 3);
    auto l = logical_divide(acc_layout, Shape<X, X, _2>{});  // (4, MMA_M, (2, MMA_N / 2)))
    return make_layout(make_layout(get<0>(l), get<2, 0>(l)), get<1>(l), get<2, 1>(l));
  }
}

////////////////////////////////////////////////////////////////////////////////////////////////////

template <typename To_type, int Numel, typename Engine, typename Layout>
inline __device__ void convert_acc(
    Tensor<Engine, Layout> const& tensor,
    cutlass::Array<To_type, Numel>& out) {
  using From_type = typename Engine::value_type;
  if constexpr (std::is_same_v<To_type, From_type>) {
    out = *reinterpret_cast<const cutlass::Array<From_type, Numel>*>(tensor.data());
  } else {
    NumericArrayConverterPPU<To_type, From_type, Numel> convert_op;
    out = convert_op(*reinterpret_cast<const cutlass::Array<From_type, Numel>*>(tensor.data()));
  }
}

////////////////////////////////////////////////////////////////////////////////////////////////////

template <typename Engine, typename Layout, typename EngineOut>
CUTLASS_DEVICE void convert_type_out(Tensor<Engine, Layout> const& tensor, Tensor<EngineOut, Layout>& out) {
  using From_type = typename Engine::value_type;
  using To_type = typename EngineOut::value_type;
  static constexpr int FragmentSize =
      std::max(sizeof(From_type) / sizeof(To_type), sizeof(To_type) / sizeof(From_type));
  static_assert(CUTE_STATIC_V(size(tensor)) % FragmentSize == 0,
                "Fragment size does not vectorize properly");
  Tensor frag = recast<cutlass::Array<From_type, FragmentSize> const>(tensor);
  Tensor out_frg = recast<cutlass::Array<To_type, FragmentSize>>(out);
  static_assert(size(frag) == size(out_frg));
  cutlass::NumericArrayConverter<To_type, From_type, FragmentSize> convert_op;
#pragma unroll
  for (int i = 0; i < size(frag); ++i) {
    out_frg[i] = convert_op(frag[i]);
  }
}

////////////////////////////////////////////////////////////////////////////////////////////////////

template <int N>
CUTE_HOST_DEVICE void cp_async_wait() {
#if defined(CUTE_ARCH_CP_ASYNC_PPU_ENABLED)
  asm volatile("ppu.cp.async.wait_group %0;\n" ::"n"(N));
#else
  (void)N;
#endif
}

////////////////////////////////////////////////////////////////////////////////////////////////////

template <bool A_in_regs = false, bool B_in_regs = false, bool SwapAB = false,
          typename Tensor0, typename Tensor1, typename Tensor2, typename Tensor3, typename Tensor4,
          typename TiledMma, typename TiledCopyA, typename TiledCopyB, typename ThrCopyA,
          typename ThrCopyB, typename Hook>
CUTLASS_DEVICE void gemm_sm80(Tensor0& acc, Tensor1& tCrA, Tensor2& tCrB, Tensor3 const& tCsA,
                              Tensor4 const& tCsB, TiledMma tiled_mma,
                              TiledCopyA smem_tiled_copy_A, TiledCopyB smem_tiled_copy_B,
                              ThrCopyA smem_thr_copy_A, ThrCopyB smem_thr_copy_B, Hook fn) {
  if constexpr (SwapAB) {
    gemm_sm80<B_in_regs, A_in_regs>(acc, tCrB, tCrA, tCsB, tCsA, tiled_mma, smem_tiled_copy_B,
                                    smem_tiled_copy_A, smem_thr_copy_B, smem_thr_copy_A, fn);
  } else {
    CUTE_STATIC_ASSERT_V(size<1>(tCrA) == size<1>(acc));  // MMA_M
    CUTE_STATIC_ASSERT_V(size<1>(tCrB) == size<2>(acc));  // MMA_N
    CUTE_STATIC_ASSERT_V(size<2>(tCrA) == size<2>(tCrB));  // MMA_K
    Tensor tCrA_copy_view = smem_thr_copy_A.retile_D(tCrA);
    CUTE_STATIC_ASSERT_V(size<1>(tCsA) == size<1>(tCrA_copy_view));  // M
    Tensor tCrB_copy_view = smem_thr_copy_B.retile_D(tCrB);
    CUTE_STATIC_ASSERT_V(size<1>(tCsB) == size<1>(tCrB_copy_view));  // N
    #pragma hggc mmatiestrictly
    {
      #pragma unroll
      for (int i = 0; i < size<2>(tCrA); ++i) {
        if (!A_in_regs) {
          cute::copy(smem_tiled_copy_A, tCsA(_, _, i), tCrA_copy_view(_, _, i));
        }
        if (!B_in_regs) {
          cute::copy(smem_tiled_copy_B, tCsB(_, _, i), tCrB_copy_view(_, _, i));
        }
        if constexpr (!std::is_same_v<Hook, std::nullptr_t>) {
          if (i == 0) {
            fn();
          }
        }
        cute::gemm(tiled_mma, tCrA(_, _, i), tCrB(_, _, i), acc);
      }
    }
  }
}

////////////////////////////////////////////////////////////////////////////////////////////////////

template <typename Tensor0, typename Tensor1, typename Tensor2, typename Tensor3, typename TiledMma,
          typename TiledCopy, typename ThrCopy>
CUTLASS_DEVICE void gemm_rs_sm80(Tensor0& acc, Tensor1& tCrA, Tensor2& tCrB, Tensor3 const& tCsB,
                                 TiledMma tiled_mma, TiledCopy smem_tiled_copy_B,
                                 ThrCopy smem_thr_copy_B) {
  CUTE_STATIC_ASSERT_V(size<1>(tCrA) == size<1>(acc));  // MMA_M
  CUTE_STATIC_ASSERT_V(size<1>(tCrB) == size<2>(acc));  // MMA_N
  CUTE_STATIC_ASSERT_V(size<2>(tCrA) == size<2>(tCrB));  // MMA_K
  Tensor tCrB_copy_view = smem_thr_copy_B.retile_D(tCrB);
  CUTE_STATIC_ASSERT_V(size<1>(tCsB) == size<1>(tCrB_copy_view));  // N
  #pragma hggc mmatiestrictly
  {
    #pragma unroll
    for (int i = 0; i < size<2>(tCrA); ++i) {
      cute::copy(smem_tiled_copy_B, tCsB(_, _, i), tCrB_copy_view(_, _, i));
      cute::gemm(tiled_mma, tCrA(_, _, i), tCrB(_, _, i), acc);
    }
  }
}

////////////////////////////////////////////////////////////////////////////////////////////////////

// Global -> shared copy with OOB zero-fill via PPU_CP_ASYNC_CACHEGLOBAL_ZFILL::with(pred).
// Default Clear_OOB_MN=true so OOB rows are zero-filled instead of leaving stale smem.
template <bool Is_even_MN = true, bool Is_even_K = true, bool Clear_OOB_MN = true, bool Clear_OOB_K = true,
          class CopyAtom, class TV, class Tiler, typename Engine0, typename Layout0, typename Engine1,
          typename Layout1, typename Engine2, typename Layout2, typename Engine3, typename Layout3>
CUTLASS_DEVICE void copy(TiledCopy<CopyAtom, TV, Tiler>& tiled_copy, Tensor<Engine0, Layout0> const& S,
                         Tensor<Engine1, Layout1>& D, Tensor<Engine2, Layout2> const& identity_MN,
                         Tensor<Engine3, Layout3> const& predicate_K, const int max_MN = 0) {
  if constexpr (cute::is_mix_iterator<typename Engine0::iterator>::value) {
    // AIU bulk copy: one warp issues the whole tile; hardware padz zero-fills
    // out-of-bounds rows/columns based on the descriptor dimensions.
    const int warp_idx = __ppu_read_firstlane(threadIdx.x / 32);
    if (warp_idx == 0) {
      if constexpr (!Is_even_MN) {
        tiled_copy.desc_.dim_h = max_MN;
      }
      cute::copy(tiled_copy, S, D);
    }
    return;
  }
  auto copy_atom = static_cast<CopyAtom const&>(tiled_copy);
  CUTE_STATIC_ASSERT_V(rank(S) == Int<3>{});
  CUTE_STATIC_ASSERT_V(rank(D) == Int<3>{});
  CUTE_STATIC_ASSERT_V(size<0>(S) == size<0>(D));  // MMA
  CUTE_STATIC_ASSERT_V(size<1>(S) == size<1>(D));  // MMA_M
  CUTE_STATIC_ASSERT_V(size<2>(S) == size<2>(D));  // MMA_K
  static_assert(!(Clear_OOB_MN && !Clear_OOB_K));
  auto has_with_bool =
      cute::is_valid([](auto t) -> void_t<decltype(declval<typename decltype(t)::Traits>().with(true))> {},
                     copy_atom);
  #pragma unroll
  for (int m = 0; m < size<1>(S); ++m) {
    bool predicate_mn = Is_even_MN || get<0>(identity_MN(_0{}, m, _0{})) < max_MN;
    if constexpr (Is_even_MN || !Clear_OOB_MN) {
      if (Is_even_MN || predicate_mn) {
        #pragma unroll
        for (int k = 0; k < size<2>(S); ++k) {
          if constexpr (Is_even_K || !Clear_OOB_K) {
            if (Is_even_K || predicate_K(k)) {
              cute::copy(copy_atom, S(_, m, k), D(_, m, k));
            }
          } else {
            if constexpr (has_with_bool) {
              cute::copy(copy_atom.with(predicate_K(k)), S(_, m, k), D(_, m, k));
            } else {
              if (predicate_K(k)) {
                cute::copy(copy_atom, S(_, m, k), D(_, m, k));
              } else {
                cute::clear(D(_, m, k));
              }
            }
          }
        }
      }
    } else {  // Clear_OOB_MN == true && Is_even_MN == false, also implies Clear_OOB_K == true
      if constexpr (!has_with_bool) {
        if (predicate_mn) {
          #pragma unroll
          for (int k = 0; k < size<2>(S); ++k) {
            if (Is_even_K || predicate_K(k)) {
              cute::copy(copy_atom, S(_, m, k), D(_, m, k));
            } else if (Clear_OOB_K) {
              cute::clear(D(_, m, k));
            }
          }
        } else {
          cute::clear(D(_, m, _));
        }
      } else {  // combine the mn predicate with the k predicate
        #pragma unroll
        for (int k = 0; k < size<2>(S); ++k) {
          cute::copy(copy_atom.with(predicate_mn && (Is_even_K || predicate_K(k))), S(_, m, k),
                     D(_, m, k));
        }
      }
    }
  }
}

////////////////////////////////////////////////////////////////////////////////////////////////////

template <class T>
CUTE_DEVICE T warp_uniform(T a) {
  return __shfl_sync(0xffffffff, a, 0);
}

////////////////////////////////////////////////////////////////////////////////////////////////////

// Dropout multiplier: Z = keep ? scale : 0.
// Reproduces the xformers / cutlass2 mem_efficient dropout convention, which is
// also what at::_fill_mem_eff_dropout_mask_ (used by the upstream tests) emits:
// element (row, col) of head (b, h) is the curand uniform value at linear
// index L = offset_bh + row * seqlen_k + col, i.e. lane (L % 4) of the
// Philox block at counter (L / 4) with subsequence 0. Forward and backward
// share this function so they agree on every element.
__device__ __forceinline__ float fmha_dropout_z(
    uint64_t seed, uint64_t offset_bh, int row, int col, int seqlen_k,
    float dropout_prob, float scale) {
  uint64_t const linear =
      offset_bh + uint64_t(static_cast<uint32_t>(row)) * uint64_t(seqlen_k) +
      uint64_t(static_cast<uint32_t>(col));
  curandStatePhilox4_32_10_t state;
  curand_init(seed, 0, linear, &state);
  float const u = curand_uniform(&state);
  return u > dropout_prob ? scale : 0.f;
}

}  // namespace mem_eff_cutlass3
