// Instantiation TU for the f32 forward kernel (native f32 MMA atom,
// head_dim 8/16/32/64/96/128; head_dim_v may differ from head_dim).
#include <cuda_runtime.h>

#include "fmha_api.h"
#include "fmha_traits.h"
#include "fmha_kernel_forward.h"

namespace mem_eff_cutlass3 {

template <int kHeadDim, int kHeadDimV = kHeadDim>
using FmhaFwdF32Traits = FmhaFwdTraits<
    float, /*kHeadDim=*/kHeadDim, /*kBlockM=*/64, /*kBlockN=*/64,
    /*kNWarps=*/4, /*kStages=*/1, /*QInRegs=*/false, /*kHeadDimV=*/kHeadDimV>;

template <int kHeadDim, int kHeadDimV>
__global__ void __launch_bounds__(FmhaFwdF32Traits<kHeadDim, kHeadDimV>::NumMmaThreads, 1)
fmha_fwd_f32_kernel(FmhaFwdParams params) {
  extern __shared__ char smem_raw[];
  fmha_fwd_device<FmhaFwdF32Traits<kHeadDim, kHeadDimV>>(params, smem_raw);
}

template <int kHeadDim, int kHeadDimV>
bool fmha_fwd_f32_launch_impl(const FmhaFwdParams& params, cudaStream_t stream) {
  using Traits = FmhaFwdF32Traits<kHeadDim, kHeadDimV>;
  constexpr size_t smem_bytes = sizeof(typename Traits::TensorStorage);
  if (smem_bytes > 0xc000) {
    if (cudaFuncSetAttribute(
            fmha_fwd_f32_kernel<kHeadDim, kHeadDimV>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            smem_bytes) != cudaSuccess) {
      return false;
    }
  }
  dim3 const grid(
      (params.seqlen_q + Traits::kBlockM - 1) / Traits::kBlockM,
      params.num_heads, params.batch);
  fmha_fwd_f32_kernel<kHeadDim, kHeadDimV><<<grid, dim3(Traits::NumMmaThreads), smem_bytes, stream>>>(params);
  return true;
}

template <int kHeadDim>
bool fmha_fwd_f32_dispatch_v(const FmhaFwdParams& params, cudaStream_t stream) {
  switch (params.head_dim_v) {
    case 8:
    case 16:
      return fmha_fwd_f32_launch_impl<kHeadDim, 16>(params, stream);
    case 32:
      return fmha_fwd_f32_launch_impl<kHeadDim, 32>(params, stream);
    case 64:
      return fmha_fwd_f32_launch_impl<kHeadDim, 64>(params, stream);
    case 96:
      return fmha_fwd_f32_launch_impl<kHeadDim, 96>(params, stream);
    case 128:
      return fmha_fwd_f32_launch_impl<kHeadDim, 128>(params, stream);
    default:
      return false;
  }
}

bool fmha_fwd_f32_launch(const FmhaFwdParams& params, cudaStream_t stream) {
  if (params.batch > 65535 || params.num_heads > 65535) {
    return false;
  }
  switch (params.head_dim) {
    case 8:
    case 16:
      return fmha_fwd_f32_dispatch_v<16>(params, stream);
    case 32:
      return fmha_fwd_f32_dispatch_v<32>(params, stream);
    case 64:
      return fmha_fwd_f32_dispatch_v<64>(params, stream);
    case 96:
      return fmha_fwd_f32_dispatch_v<96>(params, stream);
    case 128:
      return fmha_fwd_f32_dispatch_v<128>(params, stream);
    default:
      return false;
  }
}

}  // namespace mem_eff_cutlass3
