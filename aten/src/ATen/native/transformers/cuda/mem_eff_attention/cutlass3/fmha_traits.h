// Type traits / shared-memory layout provider for the PPU0010 fwd kernel.
// Layout formulas mirror flex-flash-attention hopper/mainloop_fwd_sm80.hpp
// (non-AIU, non-FP8 path).
#pragma once

#include <type_traits>

#include <cute/tensor.hpp>
#include <cute/arch/copy.hpp>
#include <cute/arch/copy_ppu.hpp>
#include <cute/ppu_tensor_mix.hpp>
#include <cute/arch/copy_ppu0010_aiu.hpp>
#include <cute/arch/copy_ppu0015_aiu.hpp>
#include <cute/atom/copy_traits_ppu.hpp>
#include <cute/atom/copy_traits_ppu0010_aiu.hpp>
#include <cute/atom/copy_traits_ppu0015_aiu.hpp>
#include <cute/atom/mma_traits_ppu0010.hpp>
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
#include <cute/arch/mma_ppu0015.hpp>
#include <cute/atom/mma_traits_ppu0015.hpp>
#endif

#include <cutlass/array.h>
#include <cutlass/cutlass.h>
#include <cutlass/numeric_types.h>

#include "fmha_mma_f32.h"
#include "fmha_utils.h"

namespace mem_eff_cutlass3 {

using namespace cute;

// MMA atom per arch. The PPU0010 (arch 100) and PPU0015 (arch 150) tensor
// cores use different per-thread A/B/C register layouts, so the atom must
// match the arch the TU is compiled for; the smem->reg copy atoms and
// convert_layout_acc_rowcol are keyed off the same arch.
// Mirrors flex-flash-attention hopper/mainloop_fwd_sm80.hpp (kMinComputeCapability >= 89).
// Arch 170 (v900) rejects the ppu.tc02 mma instructions, so like FA it uses
// the standard mma.sync m16n8k16 atoms (16-bit); f32 keeps the arch-100 style
// ppu.mma m16n16k8 instruction paired with the PPU0015 register layouts.
template <typename Element>
using FmhaMmaAtomArch = std::conditional_t<
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 170
    std::is_same_v<Element, float>,
    MMA_Atom<FmhaF32Arch170_16x16x8_TN>,
    std::conditional_t<
        std::is_same_v<Element, cutlass::half_t>,
        MMA_Atom<PPU0015_16x8x16_F32F16F16F32_TN>,
        MMA_Atom<PPU0015_16x8x16_F32BF16BF16F32_TN>>
#elif defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
    std::is_same_v<Element, float>,
    MMA_Atom<PPU0015_16x16x8_F32F32F32F32_TN>,
    std::conditional_t<
        std::is_same_v<Element, cutlass::half_t>,
        MMA_Atom<PPU0015_16x16x16_F32F16F16F32_TN>,
        MMA_Atom<PPU0015_16x16x16_F32BF16BF16F32_TN>>
#else
    std::is_same_v<Element, float>,
    MMA_Atom<FmhaF32_16x16x8_TN>,
    std::conditional_t<
        std::is_same_v<Element, cutlass::half_t>,
        MMA_Atom<PPU0010_16x16x16_F32F16F16F32_TN>,
        MMA_Atom<PPU0010_16x16x16_F32BF16BF16F32_TN>>
#endif
    >;

// Tile table for the 16-bit forward path, following the PPU 810E (arch 80)
// geometry of flex-flash-attention tile_size_fwd_ppu.
struct FmhaFwdTileParams {
  int kBlockM;
  int kBlockN;
  int kNWarps;
  bool QInRegs;
};

constexpr FmhaFwdTileParams fmha_fwd_16b_tile_params(int head_dim) {
  // Sweep result on 810E: 64x64 / 4-warp / shared-free Q layout is the
  // fastest for the single-stage AIU (and cp.async) fwd pipeline. 128x64
  // measured slower for head_dim 128 on 810E AIU (1.18ms vs 0.80ms dense).
  (void)head_dim;
  return {64, 64, 4, false};
}

// Copy atoms for the AIU fast path (16-bit only). The shared-memory layout is
// the unswizzled (8, kBlockKGmem) atom so TSM_LD_SWZL can consume it, and the
// global->shared copy is a single AIU bulk instruction per tile.
template <typename Element, int kBlockM, int kBlockN, int kBlockKGmem, int kHeadDim,
          int kHeadDimV, bool IsF32>
struct FmhaFwdAiuAtoms;

template <typename Element, int kBlockM, int kBlockN, int kBlockKGmem, int kHeadDim,
          int kHeadDimV>
struct FmhaFwdAiuAtoms<Element, kBlockM, kBlockN, kBlockKGmem, kHeadDim, kHeadDimV, false> {
  static constexpr int kBitsPerAiuQ = kBlockM * kBlockKGmem * sizeof(Element) * 8;
  static constexpr int kBitsPerAiuKV = kBlockN * kBlockKGmem * sizeof(Element) * 8;
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
  using SmemQ = Copy_Atom<
      PPU0015_TSM_LD_SWZL<Element, kBlockM, kBlockKGmem, false, false, 1>, Element>;
  using SmemK = Copy_Atom<
      PPU0015_TSM_LD_SWZL<Element, kBlockN, kBlockKGmem, true, false,
                          kHeadDim / kBlockKGmem>, Element>;
  using SmemKVt = Copy_Atom<
      PPU0015_TSM_LD_SWZL<Element, kBlockN, kBlockKGmem, true, true,
                          kHeadDimV / kBlockKGmem>, Element>;
  using LoadQ = PPU0015_AIU_LOAD<
      cute::C<kBitsPerAiuQ>, Element, false, kBlockM, kBlockKGmem>;
  using LoadKV = PPU0015_AIU_LOAD<
      cute::C<kBitsPerAiuKV>, Element, false, kBlockN, kBlockKGmem>;
#else
  using SmemQ = Copy_Atom<
      PPU0010_TSM_LD_SWZL<Element, kBlockM, kBlockKGmem, false, false, 1>, Element>;
  using SmemK = Copy_Atom<
      PPU0010_TSM_LD_SWZL<Element, kBlockN, kBlockKGmem, false, false,
                          kHeadDim / kBlockKGmem>, Element>;
  using SmemKVt = Copy_Atom<
      PPU0010_TSM_LD_SWZL<Element, kBlockN, kBlockKGmem, false, true,
                          kHeadDimV / kBlockKGmem>, Element>;
  using LoadQ = PPU0010_AIU_LOAD<cute::C<kBitsPerAiuQ>, Element, false>;
  using LoadKV = PPU0010_AIU_LOAD<cute::C<kBitsPerAiuKV>, Element, false>;
#endif
  using GmemQ = decltype(make_tiled_copy(
      Copy_Atom<LoadQ, Element>{},
      Layout<Shape<_1, _1>, Stride<_1, _1>>{},
      Layout<Shape<Int<kBlockM>, Int<kBlockKGmem>>>{}));
  using GmemKV = decltype(make_tiled_copy(
      Copy_Atom<LoadKV, Element>{},
      Layout<Shape<_1, _1>, Stride<_1, _1>>{},
      Layout<Shape<Int<kBlockN>, Int<kBlockKGmem>>>{}));
};

template <typename Element, int kBlockM, int kBlockN, int kBlockKGmem, int kHeadDim,
          int kHeadDimV>
struct FmhaFwdAiuAtoms<Element, kBlockM, kBlockN, kBlockKGmem, kHeadDim, kHeadDimV, true> {
  using SmemQ = void;
  using SmemK = void;
  using SmemKVt = void;
  using GmemQ = void;
  using GmemKV = void;
};

template <typename Element_, int kHeadDim_, int kBlockM_, int kBlockN_, int kNWarps_, int kStages_,
          bool QInRegs_ = false, int kHeadDimV_ = kHeadDim_, bool UseAIU_ = false>
struct FmhaFwdTraits {
  using Element = Element_;
  static constexpr int kHeadDim = kHeadDim_;
  static constexpr int kHeadDimV = kHeadDimV_;
  static constexpr int kBlockM = kBlockM_;
  static constexpr int kBlockN = kBlockN_;
  static constexpr int kNWarps = kNWarps_;
  static constexpr int kStages = kStages_;
  static constexpr bool Q_in_regs = QInRegs_;
  // The AIU TSM-load path needs the arch-100/150 AIU instructions; arch 170
  // (v900) does not support them (same policy as flex-flash-attention, AIU
  // only for __HGGC_ARCH__ <= 150), so fall back to the LDSM/cp.async path.
  static constexpr bool UseAIU =
      UseAIU_ &&
#if defined(__HGGC_ARCH__)
      (__HGGC_ARCH__ == 100 || __HGGC_ARCH__ == 150)
#else
      false
#endif
      ;
  static_assert(!(UseAIU && std::is_same_v<Element, float>),
                "AIU TSM load path is only implemented for 16-bit elements");
  static constexpr bool Share_QV_Smem = Q_in_regs;

  using TileShape_MNK = Shape<Int<kBlockM>, Int<kBlockN>, Int<kHeadDim>>;
  using TileShape_MNK_PV = Shape<Int<kBlockM>, Int<kHeadDimV>, Int<kBlockN>>;

  using MMA_Atom_Arch = FmhaMmaAtomArch<Element>;

  static constexpr int kMmaK = std::is_same_v<Element, float> ? 8 : 16;
  using TiledMma = TiledMMA<MMA_Atom_Arch, Layout<Shape<Int<kNWarps>, _1, _1>>,
                            Tile<Int<16 * kNWarps>, _16, Int<kMmaK>>>;
  static constexpr int NumMmaThreads = size(TiledMma{});

  static constexpr int kGmemElemsPerLoad = sizeof(cute::uint128_t) / sizeof(Element);
  static constexpr int kHeadDimGCD = cute::gcd(kHeadDim, kHeadDimV);
  static_assert(kHeadDimGCD % kGmemElemsPerLoad == 0,
                "Headdim and HeaddimV must be a multiple of kGmemElemsPerLoad");
  static constexpr int kBytePerRow = kHeadDimGCD * sizeof(Element);
  static constexpr int kBlockKGmem =
      (kBytePerRow % 128 == 0 ? 128 : (kBytePerRow % 64 == 0 ? 64 : 32)) / sizeof(Element);

  static constexpr int kSwizzle =
      kBlockKGmem == 128 ? 4 : (kBlockKGmem == 64 ? 3 : (kBlockKGmem == 32 ? 2 : 1));
  static constexpr int kSwizzleBase = sizeof(Element) == 4 ? 2 : (sizeof(Element) == 2 ? 3 : 4);

  using SmemLayoutAtomQKVBase =
      Layout<Shape<_8, Int<kBlockKGmem>>, Stride<Int<kBlockKGmem>, _1>>;
  using SmemLayoutAtomQKV = std::conditional_t<
      UseAIU,
      SmemLayoutAtomQKVBase,
      decltype(composition(
          Swizzle<kSwizzle, kSwizzleBase, kSwizzleBase>{},
          SmemLayoutAtomQKVBase{}))>;

  using SmemLayoutQ =
      decltype(tile_to_shape(SmemLayoutAtomQKV{}, select<0, 2>(TileShape_MNK{})));
  using SmemLayoutK = decltype(tile_to_shape(
      SmemLayoutAtomQKV{},
      make_shape(shape<1>(TileShape_MNK{}), shape<2>(TileShape_MNK{}), Int<kStages>{})));
  using SmemLayoutV = decltype(tile_to_shape(
      SmemLayoutAtomQKV{},
      make_shape(shape<2>(TileShape_MNK_PV{}), shape<1>(TileShape_MNK_PV{}), Int<kStages>{})));
  using SmemLayoutVt = decltype(composition(
      SmemLayoutV{},
      make_ordered_layout(
          make_shape(shape<1>(TileShape_MNK_PV{}), shape<2>(TileShape_MNK_PV{}), Int<kStages>{}),
          Step<_2, _1, _3>{})));

  using SmemCopyAtom = std::conditional_t<
      std::is_same_v<Element, float>,
      Copy_Atom<UniversalCopy<cute::uint32_t>, Element>,
      Copy_Atom<PPU_U32x4_LDSM_N, Element>>;
  using SmemCopyAtomTransposed = std::conditional_t<
      std::is_same_v<Element, float>,
      Copy_Atom<UniversalCopy<cute::uint32_t>, Element>,
      Copy_Atom<PPU_U16x8_LDSM_T, Element>>;
  using AiuAtoms = FmhaFwdAiuAtoms<
      Element, kBlockM, kBlockN, kBlockKGmem, kHeadDim, kHeadDimV,
      std::is_same_v<Element, float>>;
  using SmemCopyAtomQ =
      std::conditional_t<UseAIU, typename AiuAtoms::SmemQ, SmemCopyAtom>;
  using SmemCopyAtomK =
      std::conditional_t<UseAIU, typename AiuAtoms::SmemK, SmemCopyAtom>;
  using SmemCopyAtomKVt =
      std::conditional_t<UseAIU, typename AiuAtoms::SmemKVt, SmemCopyAtomTransposed>;

  // P staging layout (used by the f32 path, which stages P through smem
  // before the PV gemm; 1-element placeholder otherwise).
  static constexpr int kPBlockN = kBlockN % 64 == 0 ? 64 : (kBlockN % 32 == 0 ? 32 : 16);
  static constexpr int kSwizzlePdS = sizeof(Element) == 4 ? 2 : 3;
  using SmemLayoutAtomP = decltype(composition(
      Swizzle<kSwizzlePdS, kSwizzleBase, kSwizzleBase>{},
      Layout<Shape<Int<kBlockM>, Int<kPBlockN>>, Stride<Int<kPBlockN>, _1>>{}));
  using SmemLayoutP = decltype(tile_to_shape(
      SmemLayoutAtomP{}, make_shape(Int<kBlockM>{}, Int<kBlockN>{})));
  using R2SCopyAtom = Copy_Atom<AutoVectorizingCopyWithAssumedAlignment<128>, Element>;
  static constexpr int kSmemPStorageSize =
      std::is_same_v<Element, float> ? cute::cosize_v<SmemLayoutP> : 1;

  using GmemCopyAtom = Copy_Atom<PPU_CP_ASYNC_CACHEGLOBAL_ZFILL<cute::uint128_t>, Element>;
  static constexpr int kGmemThreadsPerRow = kBlockKGmem / kGmemElemsPerLoad;
  static_assert(NumMmaThreads % kGmemThreadsPerRow == 0,
                "NumMmaThreads must be a multiple of kGmemThreadsPerRow");
  using GmemLayoutAtom =
      Layout<Shape<Int<NumMmaThreads / kGmemThreadsPerRow>, Int<kGmemThreadsPerRow>>,
             Stride<Int<kGmemThreadsPerRow>, _1>>;
  using GmemTiledCopyQKV = decltype(make_tiled_copy(
      GmemCopyAtom{}, GmemLayoutAtom{}, Layout<Shape<_1, Int<kGmemElemsPerLoad>>>{}));
  using GmemTiledCopyQ =
      std::conditional_t<UseAIU, typename AiuAtoms::GmemQ, GmemTiledCopyQKV>;
  using GmemTiledCopyKV =
      std::conditional_t<UseAIU, typename AiuAtoms::GmemKV, GmemTiledCopyQKV>;
  static_assert(kBlockM % CUTE_STATIC_V(shape<0>(GmemLayoutAtom{})) == 0);

  struct CUTE_ALIGNAS(128) TensorStorageSharedQV {
    union {
      cute::array_aligned<Element, cute::cosize_v<SmemLayoutV>> smem_v;
      cute::array_aligned<Element, cute::cosize_v<SmemLayoutQ>> smem_q;
    };
    cute::array_aligned<Element, cute::cosize_v<SmemLayoutK>> smem_k;
    cute::array_aligned<Element, kSmemPStorageSize> smem_p;
  };

  struct CUTE_ALIGNAS(128) TensorStorageSeparateQV {
    cute::array_aligned<Element, cute::cosize_v<SmemLayoutV>> smem_v;
    cute::array_aligned<Element, cute::cosize_v<SmemLayoutK>> smem_k;
    cute::array_aligned<Element, cute::cosize_v<SmemLayoutQ>> smem_q;
    cute::array_aligned<Element, kSmemPStorageSize> smem_p;
  };

  using TensorStorage =
      std::conditional_t<Share_QV_Smem, TensorStorageSharedQV, TensorStorageSeparateQV>;
};

// Shared-memory layout / copy atoms for the backward dQ & dKV kernels.
// Formulas mirror flex-flash-attention hopper/mainloop_bwd_sm80.hpp
// (non-AIU path, SdP/dKV/dQ swapAB all false). kStages controls double
// buffering of the streamed operands (K/V in dQ, Q/dO in dKV).
template <typename Element_, int kHeadDim_, int kBlockM_ = 64, int kBlockN_ = 64,
          int kNWarps_ = 4, int kStages_ = 1, int kHeadDimV_ = kHeadDim_>
struct FmhaBwdTraits {
  using Element = Element_;
  static constexpr int kHeadDim = kHeadDim_;
  static constexpr int kHeadDimV = kHeadDimV_;
  static constexpr int kBlockM = kBlockM_;
  static constexpr int kBlockN = kBlockN_;
  static constexpr int kNWarps = kNWarps_;
  static constexpr int kStages = kStages_;

  using TileShape_MNK = Shape<Int<kBlockM>, Int<kBlockN>, Int<kHeadDim>>;
  using TileShape_MNKV = Shape<Int<kBlockM>, Int<kBlockN>, Int<kHeadDimV>>;

  using MMA_Atom_Arch = FmhaMmaAtomArch<Element>;

  static constexpr int kMmaK = std::is_same_v<Element, float> ? 8 : 16;
  using TiledMma = TiledMMA<MMA_Atom_Arch, Layout<Shape<Int<kNWarps>, _1, _1>>,
                            Tile<Int<16 * kNWarps>, _16, Int<kMmaK>>>;
  static constexpr int NumMmaThreads = size(TiledMma{});

  static constexpr int kGmemElemsPerLoad = sizeof(cute::uint128_t) / sizeof(Element);
  static constexpr int kHeadDimGCD = cute::gcd(kHeadDim, kHeadDimV);
  static_assert(kHeadDimGCD % kGmemElemsPerLoad == 0,
                "Headdim and HeaddimV must be a multiple of kGmemElemsPerLoad");
  static constexpr int kBytePerRow = kHeadDimGCD * sizeof(Element);
  static constexpr int kBlockKGmem =
      (kBytePerRow % 128 == 0 ? 128 : (kBytePerRow % 64 == 0 ? 64 : 32)) / sizeof(Element);

  static constexpr int kSwizzle =
      kBlockKGmem == 128 ? 4 : (kBlockKGmem == 64 ? 3 : (kBlockKGmem == 32 ? 2 : 1));
  static constexpr int kSwizzleBase = sizeof(Element) == 4 ? 2 : (sizeof(Element) == 2 ? 3 : 4);

  using SmemLayoutAtomQKV = decltype(composition(
      Swizzle<kSwizzle, kSwizzleBase, kSwizzleBase>{},
      Layout<Shape<_8, Int<kBlockKGmem>>, Stride<Int<kBlockKGmem>, _1>>{}));

  using SmemLayoutQ = decltype(tile_to_shape(SmemLayoutAtomQKV{},
      make_shape(Int<kBlockM>{}, Int<kHeadDim>{})));
  using SmemLayoutdO = decltype(tile_to_shape(SmemLayoutAtomQKV{},
      make_shape(Int<kBlockM>{}, Int<kHeadDimV>{})));
  using SmemLayoutK = decltype(tile_to_shape(SmemLayoutAtomQKV{},
      make_shape(Int<kBlockN>{}, Int<kHeadDim>{})));
  using SmemLayoutV = decltype(tile_to_shape(SmemLayoutAtomQKV{},
      make_shape(Int<kBlockN>{}, Int<kHeadDimV>{})));
  using SmemLayoutQStaged = decltype(tile_to_shape(SmemLayoutAtomQKV{},
      make_shape(Int<kBlockM>{}, Int<kHeadDim>{}, Int<kStages>{})));
  using SmemLayoutdOStaged = decltype(tile_to_shape(SmemLayoutAtomQKV{},
      make_shape(Int<kBlockM>{}, Int<kHeadDimV>{}, Int<kStages>{})));
  using SmemLayoutKStaged = decltype(tile_to_shape(SmemLayoutAtomQKV{},
      make_shape(Int<kBlockN>{}, Int<kHeadDim>{}, Int<kStages>{})));
  using SmemLayoutVStaged = decltype(tile_to_shape(SmemLayoutAtomQKV{},
      make_shape(Int<kBlockN>{}, Int<kHeadDimV>{}, Int<kStages>{})));

  // Transposed views (same physical storage as the non-transposed layouts).
  using SmemLayoutQt = decltype(composition(SmemLayoutQ{},
      make_layout(make_shape(Int<kHeadDim>{}, Int<kBlockM>{}),
                  make_stride(Int<kBlockM>{}, _1{}))));
  using SmemLayoutdOt = decltype(composition(SmemLayoutdO{},
      make_layout(make_shape(Int<kHeadDimV>{}, Int<kBlockM>{}),
                  make_stride(Int<kBlockM>{}, _1{}))));
  using SmemLayoutKt = decltype(composition(SmemLayoutK{},
      make_layout(make_shape(Int<kHeadDim>{}, Int<kBlockN>{}),
                  make_stride(Int<kBlockN>{}, _1{}))));
  using SmemLayoutQtStaged = decltype(composition(SmemLayoutQStaged{},
      make_layout(make_shape(Int<kHeadDim>{}, Int<kBlockM>{}, Int<kStages>{}),
                  make_stride(Int<kBlockM>{}, _1{}, Int<kBlockM * kHeadDim>{}))));
  using SmemLayoutdOtStaged = decltype(composition(SmemLayoutdOStaged{},
      make_layout(make_shape(Int<kHeadDimV>{}, Int<kBlockM>{}, Int<kStages>{}),
                  make_stride(Int<kBlockM>{}, _1{}, Int<kBlockM * kHeadDimV>{}))));
  using SmemLayoutKtStaged = decltype(composition(SmemLayoutKStaged{},
      make_layout(make_shape(Int<kHeadDim>{}, Int<kBlockN>{}, Int<kStages>{}),
                  make_stride(Int<kBlockN>{}, _1{}, Int<kBlockN * kHeadDim>{}))));

  static constexpr int kPBlockN = kBlockN % 64 == 0 ? 64 : (kBlockN % 32 == 0 ? 32 : 16);
  static constexpr int kSwizzlePdS = sizeof(Element) == 4 ? 2 : 3;
  using SmemLayoutAtomPdS = decltype(composition(
      Swizzle<kSwizzlePdS, kSwizzleBase, kSwizzleBase>{},
      Layout<Shape<Int<kBlockM>, Int<kPBlockN>>, Stride<Int<kPBlockN>, _1>>{}));
  using SmemLayoutPdS = decltype(tile_to_shape(SmemLayoutAtomPdS{},
      make_shape(Int<kBlockM>{}, Int<kBlockN>{})));
  using SmemLayoutPdSt = decltype(composition(SmemLayoutPdS{},
      make_layout(make_shape(Int<kBlockN>{}, Int<kBlockM>{}),
                  make_stride(Int<kBlockM>{}, _1{}))));

  using SmemCopyAtom = std::conditional_t<
      std::is_same_v<Element, float>,
      Copy_Atom<UniversalCopy<cute::uint32_t>, Element>,
      Copy_Atom<PPU_U32x4_LDSM_N, Element>>;
  using SmemCopyAtomTransposed = std::conditional_t<
      std::is_same_v<Element, float>,
      Copy_Atom<UniversalCopy<cute::uint32_t>, Element>,
      Copy_Atom<PPU_U16x8_LDSM_T, Element>>;
  using R2SCopyAtom = Copy_Atom<AutoVectorizingCopyWithAssumedAlignment<128>, Element>;

  using GmemCopyAtom = Copy_Atom<PPU_CP_ASYNC_CACHEGLOBAL_ZFILL<cute::uint128_t>, Element>;
  static constexpr int kGmemThreadsPerRow = kBlockKGmem / kGmemElemsPerLoad;
  static_assert(NumMmaThreads % kGmemThreadsPerRow == 0,
                "NumMmaThreads must be a multiple of kGmemThreadsPerRow");
  using GmemLayoutAtom =
      Layout<Shape<Int<NumMmaThreads / kGmemThreadsPerRow>, Int<kGmemThreadsPerRow>>,
             Stride<Int<kGmemThreadsPerRow>, _1>>;
  using GmemTiledCopyQKV = decltype(make_tiled_copy(
      GmemCopyAtom{}, GmemLayoutAtom{}, Layout<Shape<_1, Int<kGmemElemsPerLoad>>>{}));

  struct CUTE_ALIGNAS(128) TensorStorageDQ {
    cute::array_aligned<Element, cute::cosize_v<SmemLayoutQ>> smem_q;
    cute::array_aligned<Element, cute::cosize_v<SmemLayoutdO>> smem_do;
    cute::array_aligned<Element, cute::cosize_v<SmemLayoutKStaged>> smem_k;
    cute::array_aligned<Element, cute::cosize_v<SmemLayoutVStaged>> smem_v;
    cute::array_aligned<Element, cute::cosize_v<SmemLayoutPdS>> smem_ds;
  };

  struct CUTE_ALIGNAS(128) TensorStorageDKV {
    cute::array_aligned<Element, cute::cosize_v<SmemLayoutQStaged>> smem_q;
    cute::array_aligned<Element, cute::cosize_v<SmemLayoutdOStaged>> smem_do;
    cute::array_aligned<Element, cute::cosize_v<SmemLayoutK>> smem_k;
    cute::array_aligned<Element, cute::cosize_v<SmemLayoutV>> smem_v;
    cute::array_aligned<Element, cute::cosize_v<SmemLayoutPdS>> smem_p;
    cute::array_aligned<Element, cute::cosize_v<SmemLayoutPdS>> smem_ds;
  };
};

}  // namespace mem_eff_cutlass3
