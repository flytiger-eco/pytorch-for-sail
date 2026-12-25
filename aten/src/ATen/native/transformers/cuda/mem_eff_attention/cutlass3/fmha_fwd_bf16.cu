// Instantiation TU for the bf16 forward kernel (PPU0010 atom, head_dim 16..256).
#include <cuda_runtime.h>

#include "fmha_api.h"
#include "fmha_traits.h"
#include "fmha_kernel_forward.h"

namespace mem_eff_cutlass3 {

template <int kHeadDim>
using FmhaFwdBF16Traits = FmhaFwdTraits<
    cutlass::bfloat16_t, /*kHeadDim=*/kHeadDim,
    /*kBlockM=*/fmha_fwd_16b_tile_params(kHeadDim).kBlockM,
    /*kBlockN=*/fmha_fwd_16b_tile_params(kHeadDim).kBlockN,
    /*kNWarps=*/fmha_fwd_16b_tile_params(kHeadDim).kNWarps,
    /*kStages=*/1,
    /*QInRegs=*/fmha_fwd_16b_tile_params(kHeadDim).QInRegs,
    /*kHeadDimV=*/kHeadDim,
    /*UseAIU=*/(kHeadDim != 16)>;

template <int kHeadDim>
__global__ void __launch_bounds__(FmhaFwdBF16Traits<kHeadDim>::NumMmaThreads, 1)
fmha_fwd_bf16_kernel(FmhaFwdParams params) {
  extern __shared__ char smem_raw[];
  fmha_fwd_device<FmhaFwdBF16Traits<kHeadDim>>(params, smem_raw);
}

template <int kHeadDim>
bool fmha_fwd_bf16_launch_impl(const FmhaFwdParams& params, cudaStream_t stream) {
  using Traits = FmhaFwdBF16Traits<kHeadDim>;
  constexpr size_t smem_bytes = sizeof(typename Traits::TensorStorage);
  if (smem_bytes > 0xc000) {
    if (cudaFuncSetAttribute(
            fmha_fwd_bf16_kernel<kHeadDim>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            smem_bytes) != cudaSuccess) {
      return false;
    }
  }
  dim3 const grid(
      (params.seqlen_q + Traits::kBlockM - 1) / Traits::kBlockM,
      params.num_heads, params.batch);
  fmha_fwd_bf16_kernel<kHeadDim><<<grid, dim3(Traits::NumMmaThreads), smem_bytes, stream>>>(params);
  return true;
}

bool fmha_fwd_bf16_launch(const FmhaFwdParams& params, cudaStream_t stream) {
  if (params.head_dim != params.head_dim_v) {
    return false;
  }
  if (params.batch > 65535 || params.num_heads > 65535) {
    return false;
  }
  switch (params.head_dim) {
    case 8:
    case 16:
      return fmha_fwd_bf16_launch_impl<16>(params, stream);
    case 32:
      return fmha_fwd_bf16_launch_impl<32>(params, stream);
    case 64:
      return fmha_fwd_bf16_launch_impl<64>(params, stream);
    case 96:
      return fmha_fwd_bf16_launch_impl<96>(params, stream);
    case 128:
      return fmha_fwd_bf16_launch_impl<128>(params, stream);
    case 160:
      return fmha_fwd_bf16_launch_impl<160>(params, stream);
    case 192:
      return fmha_fwd_bf16_launch_impl<192>(params, stream);
    case 224:
      return fmha_fwd_bf16_launch_impl<224>(params, stream);
    case 256:
      return fmha_fwd_bf16_launch_impl<256>(params, stream);
    default:
      return false;
  }
}

}  // namespace mem_eff_cutlass3
