// PPU0015 (sm8.9) ACTLIZE C++ grouped GEMM (bf16) device code.
// Compiled by hgcc (NOT nvcc): actlize include/ppu headers require the hggc
// runtime layer. Assembly verified in Track B (ut/grouped_gemm/trackb):
//   config::DefaultGemm_AIU_Operand + GetAiuMmaInst (ACOMPUTE_VERSION=10500)
//   -> MainloopPPUAiuBatchArray<3> -> GemmUniversal kGrouped (GroupScheduler).
// Zero D2H: a device-side prepare kernel reads `offs` and builds per-group
// pointer/stride/problem-shape arrays consumed by the persistent scheduler.
// Tile config 128x256x64 / stages=3 is the swept optimum (17 tile variants +
// 12 scheduler variants; swizzle/raster/grid knobs give no gain on grouped).
#define ACOMPUTE_VERSION 10500

#include "cutlass/cutlass.h"
#include "cute/tensor.hpp"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/group_array_problem_shape.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/util/packed_stride.hpp"

#include "ppu/ppu_include.hpp"
#include "ppu/gemm/config/gemm_operands.hpp"
#include "ppu/gemm/config/gemm_configs.hpp"

#include <cstdint>

using namespace cute;
namespace cfg = cutlass::gemm::config;

using ElementA = cutlass::bfloat16_t;
using ElementB = cutlass::bfloat16_t;
using ElementC = cutlass::bfloat16_t;
using ElementAccumulator = float;

using LayoutA = cutlass::layout::RowMajor;     // A [M,K] row-major
using LayoutB = cutlass::layout::ColumnMajor;  // B [G,K,N] col-major per group
using LayoutC = cutlass::layout::RowMajor;     // D [M,N] row-major (padded ld)

constexpr int AlignmentA = 8;
constexpr int AlignmentB = 8;
constexpr int AlignmentC = 8;

constexpr int BM = 128, BN = 256, BK = 64;
constexpr int WarpM = 64, WarpN = 32;
constexpr int kStages = 3;

using TileShape = Shape<Int<BM>, Int<BN>, Int<BK>>;
using ClusterShape = Shape<_1, _1, _1>;
using EpilogueSchedule = cutlass::epilogue::PtrArrayNoSmemWarpSpecialized;

using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
    cutlass::arch::PPU0010, cutlass::arch::OpClassTensorOp,
    TileShape, ClusterShape,
    cutlass::epilogue::collective::EpilogueTileAuto,
    ElementAccumulator, ElementAccumulator,
    ElementC, LayoutC *, AlignmentC,
    ElementC, LayoutC *, AlignmentC,
    EpilogueSchedule>::CollectiveOp;

// Manual mainloop assembly (builder is PPU0010-hardcoded); PPU0015 atoms are
// auto-selected by the ACOMPUTE_VERSION gate inside config:: helpers.
using OperandA = cfg::DefaultGemm_AIU_Operand<ElementA, false, Int<BM>, Int<BK>, false>;
using OperandB = cfg::DefaultGemm_AIU_Operand<ElementB, false, Int<BN>, Int<BK>, true>;
using MmaInst = typename cfg::GetAiuMmaInst<ElementA>::type;
using TiledMma = cute::TiledMMA<
    cute::MMA_Atom<MmaInst>,
    cute::Layout<Shape<Int<BM / WarpM>, Int<BN / WarpN>, _1>>,
    cute::Tile<_32, _32, _16>>;
using MainloopPolicy = cutlass::gemm::MainloopPPUAiuBatchArray<kStages>;
using CollectiveMainloop = cutlass::gemm::collective::CollectiveMma<
    MainloopPolicy, TileShape,
    ElementA, cutlass::detail::TagToStrideA_t<LayoutA> *,
    ElementB, cutlass::detail::TagToStrideB_t<LayoutB> *,
    TiledMma,
    typename OperandA::GmemTiledCopy, typename OperandA::SmemLayoutAtom, typename OperandA::SmemCopyAtom, cute::identity,
    typename OperandB::GmemTiledCopy, typename OperandB::SmemLayoutAtom, typename OperandB::SmemCopyAtom, cute::identity>;

using ProblemShape = cutlass::gemm::GroupProblemShape<Shape<int, int, int>>;
using GemmKernel = cutlass::gemm::kernel::GemmUniversal<ProblemShape, CollectiveMainloop, CollectiveEpilogue>;
using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;

using StrideA = typename Gemm::GemmKernel::UnderlyingStrideA;
using StrideB = typename Gemm::GemmKernel::UnderlyingStrideB;
using StrideD = typename Gemm::GemmKernel::UnderlyingStrideD;
using UnderlyingShape = typename ProblemShape::UnderlyingProblemShape;

// ---------------------------------------------------------------------------
// Device-side prepare kernel: offs -> per-group ptr/stride/shape arrays.
// Single block; G <= blockDim.x (caller enforces G <= 1024).
// ---------------------------------------------------------------------------
__global__ void ppu_gg_prepare_kernel(
    const int32_t* __restrict__ offs, int G, int N, int K,
    const ElementA* __restrict__ A, const ElementB* __restrict__ B, ElementC* __restrict__ D,
    int64_t ldD,
    const ElementA** ptr_A, const ElementB** ptr_B, ElementC** ptr_D,
    StrideA* dA, StrideB* dB, StrideD* dD, UnderlyingShape* shapes) {
  int g = threadIdx.x;
  if (g >= G) return;
  int m_start = (g == 0) ? 0 : offs[g - 1];
  int m_end = offs[g];
  int Mg = m_end - m_start;
  ptr_A[g] = A + (int64_t)m_start * K;
  ptr_B[g] = B + (int64_t)g * K * N;
  ptr_D[g] = D + (int64_t)m_start * ldD;
  dA[g] = cutlass::make_cute_packed_stride(StrideA{}, make_shape(Mg, K, Int<1>{}));
  dB[g] = cutlass::make_cute_packed_stride(StrideB{}, make_shape(N, K, Int<1>{}));
  // row-major D with padded row stride ldD (mirrors native output construction)
  dD[g] = StrideD{ldD, Int<1>{}, int64_t(0)};
  shapes[g] = make_shape(Mg, N, K);
}

// ---------------------------------------------------------------------------
// Host-side workspace cache + launcher (C bridge to the ATen-side admission
// wrapper in PPUGroupedMM.cpp; keep this TU free of ATen headers because it
// is compiled by hgcc against the hggc runtime).
// ---------------------------------------------------------------------------
namespace {
struct Workspace {
  void* ptr = nullptr;
  int cap_groups = 0;
};
Workspace g_ws;
int g_cu_count = 0;

// layout per group: ptr_A(8) ptr_B(8) ptr_D(8) dA(16) dB(16) dD(16) shape(12->16)
constexpr int64_t kPerGroup = 88;

bool ensure_workspace(int G) {
  if (G <= g_ws.cap_groups) return true;
  int cap = G < 4096 ? 4096 : G;
  if (g_ws.ptr) hggcFree(g_ws.ptr);
  hggcError_t e = hggcMalloc(&g_ws.ptr, (size_t)cap * kPerGroup);
  if (e != hggcSuccess) { g_ws.ptr = nullptr; g_ws.cap_groups = 0; return false; }
  g_ws.cap_groups = cap;
  return true;
}
}  // namespace

extern "C" int ppu_gg_grouped_mm_bf16(
    const void* A, const void* B, void* D, const int32_t* offs,
    int G, int N, int K, int64_t ldD, void* stream) {
  if (G <= 0 || G > 1024) return 1;
  if (!ensure_workspace(G)) return 2;
  if (g_cu_count == 0) {
    hggcDeviceProp props;
    int dev = 0;
    hggcGetDevice(&dev);
    hggcGetDeviceProperties(&props, dev);
    g_cu_count = props.multiProcessorCount;
  }
  char* ws = (char*)g_ws.ptr;
  auto ptr_A = (const ElementA**)ws;
  auto ptr_B = (const ElementB**)(ws + 8 * G);
  auto ptr_D = (ElementC**)(ws + 16 * G);
  auto dA = (StrideA*)(ws + 24 * G);
  auto dB = (StrideB*)(ws + 40 * G);
  auto dD = (StrideD*)(ws + 56 * G);
  auto shapes = (UnderlyingShape*)(ws + 72 * G);

  hggcStream_t s = (hggcStream_t)stream;
  ppu_gg_prepare_kernel<<<1, G, 0, s>>>(offs, G, N, K,
      (const ElementA*)A, (const ElementB*)B, (ElementC*)D, ldD,
      ptr_A, ptr_B, ptr_D, dA, dB, dD, shapes);

  cutlass::KernelHardwareInfo hw_info;
  hw_info.device_id = 0;
  hw_info.cu_count = g_cu_count;

  typename Gemm::Arguments arguments{
      cutlass::gemm::GemmUniversalMode::kGrouped,
      {G, shapes, nullptr},  // device-side problem shapes only (zero D2H)
      {ptr_A, dA, ptr_B, dB},
      {{ElementAccumulator(1.f), ElementAccumulator(0.f)}, nullptr, nullptr, ptr_D, dD},
      hw_info,
      {1, cutlass::gemm::kernel::detail::PersistentTileSchedulerPPUGroupParams<UnderlyingShape>::RasterOrderOptions::AlongM}};

  Gemm gemm;
  if (gemm.can_implement(arguments) != cutlass::Status::kSuccess) return 3;
  if (gemm.initialize(arguments, nullptr) != cutlass::Status::kSuccess) return 4;
  if (gemm.run(s) != cutlass::Status::kSuccess) return 5;
  return 0;
}