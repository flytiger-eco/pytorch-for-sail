// Instantiation TU for the bf16 backward kernels (PPU0010 atom, head_dim
// 16..256): preprocess (delta) + dQ + dKV.
#include <cuda_runtime.h>

#include "fmha_api.h"
#include "fmha_traits.h"
#include "fmha_kernel_backward.h"

namespace mem_eff_cutlass3 {

template <int kHeadDim>
using FmhaBwdBF16Traits = FmhaBwdTraits<
    cutlass::bfloat16_t, /*kHeadDim=*/kHeadDim, /*kBlockM=*/64, /*kBlockN=*/64,
    /*kNWarps=*/4, /*kStages=*/(kHeadDim <= 96 ? 2 : 1)>;

template <int kHeadDim>
__global__ void __launch_bounds__(FmhaBwdBF16Traits<kHeadDim>::NumMmaThreads, 1)
fmha_bwd_preprocess_bf16_kernel(FmhaBwdParams params) {
  fmha_bwd_preprocess_device<FmhaBwdBF16Traits<kHeadDim>>(params);
}

template <int kHeadDim>
__global__ void __launch_bounds__(FmhaBwdBF16Traits<kHeadDim>::NumMmaThreads, 1)
fmha_bwd_dq_bf16_kernel(FmhaBwdParams params) {
  extern __shared__ char smem_raw[];
  fmha_bwd_dq_device<FmhaBwdBF16Traits<kHeadDim>>(params, smem_raw);
}

template <int kHeadDim>
__global__ void __launch_bounds__(FmhaBwdBF16Traits<kHeadDim>::NumMmaThreads, 1)
fmha_bwd_dkv_bf16_kernel(FmhaBwdParams params) {
  extern __shared__ char smem_raw[];
  fmha_bwd_dkv_device<FmhaBwdBF16Traits<kHeadDim>>(params, smem_raw);
}

template <int kHeadDim>
bool fmha_bwd_preprocess_bf16_launch_impl(const FmhaBwdParams& params, cudaStream_t stream) {
  static constexpr int kBlockRows = 128;
  dim3 const grid(
      (params.seqlen_q + kBlockRows - 1) / kBlockRows,
      params.num_heads, params.batch);
  fmha_bwd_preprocess_bf16_kernel<kHeadDim>
      <<<grid, dim3(kBlockRows), 0, stream>>>(params);
  return true;
}

template <int kHeadDim>
bool fmha_bwd_bf16_launch_impl(const FmhaBwdParams& params, cudaStream_t stream) {
  using Traits = FmhaBwdBF16Traits<kHeadDim>;
  constexpr size_t smem_dq = sizeof(typename Traits::TensorStorageDQ);
  constexpr size_t smem_dkv = sizeof(typename Traits::TensorStorageDKV);
  if (smem_dq > 0xc000) {
    if (cudaFuncSetAttribute(
            fmha_bwd_dq_bf16_kernel<kHeadDim>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            smem_dq) != cudaSuccess) {
      return false;
    }
  }
  if (smem_dkv > 0xc000) {
    if (cudaFuncSetAttribute(
            fmha_bwd_dkv_bf16_kernel<kHeadDim>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            smem_dkv) != cudaSuccess) {
      return false;
    }
  }
  dim3 const grid_dq(
      (params.seqlen_q + Traits::kBlockM - 1) / Traits::kBlockM,
      params.num_heads, params.batch);
  fmha_bwd_dq_bf16_kernel<kHeadDim>
      <<<grid_dq, dim3(Traits::NumMmaThreads), smem_dq, stream>>>(params);
  dim3 const grid_dkv(
      (params.seqlen_k + Traits::kBlockN - 1) / Traits::kBlockN,
      params.num_heads, params.batch);
  fmha_bwd_dkv_bf16_kernel<kHeadDim>
      <<<grid_dkv, dim3(Traits::NumMmaThreads), smem_dkv, stream>>>(params);
  return true;
}

bool fmha_bwd_preprocess_bf16_launch(const FmhaBwdParams& params, cudaStream_t stream) {
  if (params.head_dim != params.head_dim_v) {
    return false;
  }
  if (params.batch > 65535 || params.num_heads > 65535) {
    return false;
  }
  switch (params.head_dim) {
    case 8:
    case 16:
      return fmha_bwd_preprocess_bf16_launch_impl<16>(params, stream);
    case 32:
      return fmha_bwd_preprocess_bf16_launch_impl<32>(params, stream);
    case 64:
      return fmha_bwd_preprocess_bf16_launch_impl<64>(params, stream);
    case 96:
      return fmha_bwd_preprocess_bf16_launch_impl<96>(params, stream);
    case 128:
      return fmha_bwd_preprocess_bf16_launch_impl<128>(params, stream);
    case 160:
      return fmha_bwd_preprocess_bf16_launch_impl<160>(params, stream);
    case 192:
      return fmha_bwd_preprocess_bf16_launch_impl<192>(params, stream);
    case 224:
      return fmha_bwd_preprocess_bf16_launch_impl<224>(params, stream);
    case 256:
      return fmha_bwd_preprocess_bf16_launch_impl<256>(params, stream);
    default:
      return false;
  }
}

bool fmha_bwd_bf16_launch(const FmhaBwdParams& params, cudaStream_t stream) {
  if (params.head_dim != params.head_dim_v) {
    return false;
  }
  if (params.batch > 65535 || params.num_heads > 65535) {
    return false;
  }
  switch (params.head_dim) {
    case 8:
    case 16:
      return fmha_bwd_bf16_launch_impl<16>(params, stream);
    case 32:
      return fmha_bwd_bf16_launch_impl<32>(params, stream);
    case 64:
      return fmha_bwd_bf16_launch_impl<64>(params, stream);
    case 96:
      return fmha_bwd_bf16_launch_impl<96>(params, stream);
    case 128:
      return fmha_bwd_bf16_launch_impl<128>(params, stream);
    case 160:
      return fmha_bwd_bf16_launch_impl<160>(params, stream);
    case 192:
      return fmha_bwd_bf16_launch_impl<192>(params, stream);
    case 224:
      return fmha_bwd_bf16_launch_impl<224>(params, stream);
    case 256:
      return fmha_bwd_bf16_launch_impl<256>(params, stream);
    default:
      return false;
  }
}

}  // namespace mem_eff_cutlass3
