// Native FP32 MMA atom for PPU0010 (arch100) / PPU0015 (arch150) / arch 170.
// m16n16k8 row.col f32.f32.f32.f32: 16x16x8 output tile, 4 A regs, 4 B regs,
// 8 C regs per thread (32-thread warp). Register layouts verified on 810E.
#pragma once

#include <cute/config.hpp>
#include <cute/arch/mma.hpp>
#include <cute/atom/mma_traits.hpp>
#include <cute/layout.hpp>

namespace cute {

struct FmhaF32_16x16x8_TN {
  using DRegisters = float[8];
  using ARegisters = float[4];
  using BRegisters = float[4];
  using CRegisters = float[8];

  CUTE_HOST_DEVICE static void fma(
      float& d0, float& d1, float& d2, float& d3,
      float& d4, float& d5, float& d6, float& d7,
      float const& a0, float const& a1, float const& a2, float const& a3,
      float const& b0, float const& b1, float const& b2, float const& b3,
      float const& c0, float const& c1, float const& c2, float const& c3,
      float const& c4, float const& c5, float const& c6, float const& c7) {
#ifdef __HGGC_ARCH__
#if (defined __HGGC_ARCH__) && (__HGGC_ARCH__ == 100)
    asm volatile(
        "ppu.mma.sync.aligned.m16n16k8.row.col.f32.f32.f32.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, "
        "{%16,%17,%18,%19,%20,%21,%22,%23};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3),
          "=f"(d4), "=f"(d5), "=f"(d6), "=f"(d7)
        : "f"(a0), "f"(a1), "f"(a2), "f"(a3),
          "f"(b0), "f"(b1), "f"(b2), "f"(b3),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3),
          "f"(c4), "f"(c5), "f"(c6), "f"(c7));
#elif (defined __HGGC_ARCH__) && (__HGGC_ARCH__ == 150)
    asm volatile(
        "ppu.tc02.mma.sync.aligned.m16n16k8.row.col.f32.f32.f32.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, "
        "{%16,%17,%18,%19,%20,%21,%22,%23};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3),
          "=f"(d4), "=f"(d5), "=f"(d6), "=f"(d7)
        : "f"(a0), "f"(a1), "f"(a2), "f"(a3),
          "f"(b0), "f"(b1), "f"(b2), "f"(b3),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3),
          "f"(c4), "f"(c5), "f"(c6), "f"(c7));
#else
    CUTE_INVALID_CONTROL_PATH(
        "Attempting to use FmhaF32_16x16x8_TN without device ARCH");
#endif
#else
    CUTE_INVALID_CONTROL_PATH(
        "Attempting to use FmhaF32_16x16x8_TN without __HGGC_ARCH__");
#endif
  }
};

template <>
struct MMA_Traits<FmhaF32_16x16x8_TN> {
  using ValTypeD = float;
  using ValTypeA = float;
  using ValTypeB = float;
  using ValTypeC = float;

  using Shape_MNK = Shape<_16, _16, _8>;
  using ThrID = Layout<_32>;
  using ALayout = Layout<Shape<Shape<_4, _8>, Shape<_2, _2>>,
                         Stride<Stride<_16, _1>, Stride<_64, _8>>>;
  using BLayout = Layout<Shape<Shape<_4, _8>, Shape<_2, _2>>,
                         Stride<Stride<_16, _1>, Stride<_64, _8>>>;
  using CLayout = Layout<Shape<Shape<_4, _8>, Shape<_4, _2>>,
                         Stride<Stride<_16, _1>, Stride<_64, _8>>>;
};

// On arch 170 the ppu.tc02 f32 mma is unsupported (compiler-rejected), but the
// arch-100 style ppu.mma m16n16k8 instruction is still available. On arch 170
// that instruction uses the PPU0015 (tc02-style) per-thread register layouts
// (numerically verified on v900), so this atom pairs the arch-100 instruction
// with the PPU0015 layouts.
struct FmhaF32Arch170_16x16x8_TN {
  using DRegisters = float[8];
  using ARegisters = float[4];
  using BRegisters = float[4];
  using CRegisters = float[8];

  CUTE_HOST_DEVICE static void fma(
      float& d0, float& d1, float& d2, float& d3,
      float& d4, float& d5, float& d6, float& d7,
      float const& a0, float const& a1, float const& a2, float const& a3,
      float const& b0, float const& b1, float const& b2, float const& b3,
      float const& c0, float const& c1, float const& c2, float const& c3,
      float const& c4, float const& c5, float const& c6, float const& c7) {
#if defined(__HGGC_ARCH__) && (__HGGC_ARCH__ == 170)
    asm volatile(
        "ppu.mma.sync.aligned.m16n16k8.row.col.f32.f32.f32.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, "
        "{%16,%17,%18,%19,%20,%21,%22,%23};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3),
          "=f"(d4), "=f"(d5), "=f"(d6), "=f"(d7)
        : "f"(a0), "f"(a1), "f"(a2), "f"(a3),
          "f"(b0), "f"(b1), "f"(b2), "f"(b3),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3),
          "f"(c4), "f"(c5), "f"(c6), "f"(c7));
#else
    CUTE_INVALID_CONTROL_PATH(
        "Attempting to use FmhaF32Arch170_16x16x8_TN on a non-170 ARCH");
#endif
  }
};

template <>
struct MMA_Traits<FmhaF32Arch170_16x16x8_TN> {
  using ValTypeD = float;
  using ValTypeA = float;
  using ValTypeB = float;
  using ValTypeC = float;

  using Shape_MNK = Shape<_16, _16, _8>;
  using ThrID = Layout<_32>;
  using ALayout = Layout<Shape<Shape<_4, _8>, Shape<_2, _2>>,
                         Stride<Stride<_16, _1>, Stride<_8, _64>>>;
  using BLayout = Layout<Shape<Shape<_4, _8>, Shape<_2, _2>>,
                         Stride<Stride<_16, _1>, Stride<_64, _8>>>;
  using CLayout = Layout<Shape<Shape<_4, _8>, Shape<_2, _2, _2>>,
                         Stride<Stride<_32, _1>, Stride<_16, _8, _128>>>;
};

}  // namespace cute
