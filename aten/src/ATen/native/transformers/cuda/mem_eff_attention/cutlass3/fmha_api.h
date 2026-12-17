// PPU CUTLASS 3-style mem_eff_attention: host-side POD params + launch API.
// This header is included by mem_eff_api.cu (host TU); it must stay free of
// device-only headers so it can be shared by all instantiated TUs.
#pragma once

#include <cstdint>
#include <cuda_runtime_api.h>

namespace mem_eff_cutlass3 {

struct FmhaFwdParams {
  const void* q_ptr = nullptr;
  const void* k_ptr = nullptr;
  const void* v_ptr = nullptr;
  const void* bias_ptr = nullptr;
  void* o_ptr = nullptr;
  float* lse_ptr = nullptr;
  const int32_t* cu_seqlens_q = nullptr;
  const int32_t* cu_seqlens_k = nullptr;
  const int32_t* seqlen_k_ptr = nullptr;

  int64_t q_strideB = 0, q_strideM = 0, q_strideH = 0;
  int64_t k_strideB = 0, k_strideM = 0, k_strideH = 0;
  int64_t v_strideB = 0, v_strideM = 0, v_strideH = 0;
  int64_t o_strideB = 0, o_strideM = 0, o_strideH = 0;
  int64_t bias_strideB = 0, bias_strideH = 0, bias_strideM = 0;
  int64_t lse_strideB = 0, lse_strideH = 0;

  int batch = 0;
  int num_heads = 0;
  int num_heads_k = 0;
  int seqlen_q = 0;
  int seqlen_k = 0;
  int head_dim = 0;
  int head_dim_v = 0;
  int lse_dim = 0;
  int custom_mask_type = 0;
  int window_size_left = -1;
  int window_size_right = -1;

  float softmax_scale = 0.f;
  float softmax_scale_log2 = 0.f;

  bool use_dropout = false;
  float dropout_prob = 0.f;
  float dropout_scale = 1.f;
  uint32_t dropout_keep_u8 = 255;
  uint64_t rng_seed = 0;
  uint64_t rng_offset = 0;
  // CUDA graph capture: read (seed, offset) from device pointers and publish
  // the resolved values via rng_seed_out/rng_offset_out.
  bool rng_captured = false;
  const int64_t* rng_seed_in = nullptr;
  const int64_t* rng_offset_in = nullptr;
  int64_t* rng_seed_out = nullptr;
  int64_t* rng_offset_out = nullptr;
  uint64_t rng_offset_intragraph = 0;
};

struct FmhaBwdParams {
  const void* q_ptr = nullptr;
  const void* k_ptr = nullptr;
  const void* v_ptr = nullptr;
  const void* do_ptr = nullptr;
  const void* o_ptr = nullptr;
  const void* bias_ptr = nullptr;
  float const* lse_ptr = nullptr;
  float* delta_ptr = nullptr;
  void* dq_ptr = nullptr;
  void* dk_ptr = nullptr;
  void* dv_ptr = nullptr;
  const int32_t* cu_seqlens_q = nullptr;
  const int32_t* cu_seqlens_k = nullptr;
  const int32_t* seqlen_k_ptr = nullptr;
  void* grad_bias_ptr = nullptr;

  int64_t q_strideB = 0, q_strideM = 0, q_strideH = 0;
  int64_t k_strideB = 0, k_strideM = 0, k_strideH = 0;
  int64_t v_strideB = 0, v_strideM = 0, v_strideH = 0;
  int64_t do_strideB = 0, do_strideM = 0, do_strideH = 0;
  int64_t o_strideB = 0, o_strideM = 0, o_strideH = 0;
  int64_t dq_strideB = 0, dq_strideM = 0, dq_strideH = 0;
  int64_t dk_strideB = 0, dk_strideM = 0, dk_strideH = 0;
  int64_t dv_strideB = 0, dv_strideM = 0, dv_strideH = 0;
  int64_t bias_strideB = 0, bias_strideH = 0, bias_strideM = 0;
  int64_t lse_strideB = 0, lse_strideH = 0;
  int64_t delta_strideB = 0, delta_strideH = 0;
  int64_t gb_strideB = 0, gb_strideH = 0, gb_strideM = 0;

  int batch = 0;
  int num_heads = 0;
  int seqlen_q = 0;
  int seqlen_k = 0;
  int head_dim = 0;
  int head_dim_v = 0;
  int custom_mask_type = 0;
  int window_size_left = -1;
  int window_size_right = -1;

  float softmax_scale = 0.f;
  float softmax_scale_log2 = 0.f;

  bool use_dropout = false;
  float dropout_prob = 0.f;
  float dropout_scale = 1.f;
  uint32_t dropout_keep_u8 = 255;
  uint64_t rng_seed = 0;
  uint64_t rng_offset = 0;
  bool rng_captured = false;
  const int64_t* rng_seed_in = nullptr;
  const int64_t* rng_offset_in = nullptr;
  uint64_t rng_offset_intragraph = 0;
};

// Launches the forward kernels (head_dim: 16..256 for f16/bf16, 16..128 for f32).
// Returns false if the params are not supported by this instantiation.
bool fmha_fwd_f16_launch(const FmhaFwdParams& params, cudaStream_t stream);
bool fmha_fwd_bf16_launch(const FmhaFwdParams& params, cudaStream_t stream);
bool fmha_fwd_f32_launch(const FmhaFwdParams& params, cudaStream_t stream);

// Launches the backward kernels (preprocess delta + dQ/dKV mainloop).
// Returns false if the params are not supported by this instantiation.
bool fmha_bwd_preprocess_f16_launch(const FmhaBwdParams& params, cudaStream_t stream);
bool fmha_bwd_preprocess_bf16_launch(const FmhaBwdParams& params, cudaStream_t stream);
bool fmha_bwd_preprocess_f32_launch(const FmhaBwdParams& params, cudaStream_t stream);
bool fmha_bwd_f16_launch(const FmhaBwdParams& params, cudaStream_t stream);
bool fmha_bwd_bf16_launch(const FmhaBwdParams& params, cudaStream_t stream);
bool fmha_bwd_f32_launch(const FmhaBwdParams& params, cudaStream_t stream);

}  // namespace mem_eff_cutlass3
