"""PPU (sm8.9 / ZW-M890P) override for aten::_grouped_mm (BF16/FP16) and
aten::_scaled_grouped_mm (FP8 e4m3 rowwise), backed by a tuned Triton
persistent fused grouped-GEMM kernel (zero D2H, single kernel).

Dispatch:
  cond matches the tuned fast subset (2d x 3d + offs, row-major A, 16-element
  aligned K/N, bf16/fp16 or e4m3 rowwise) -> Triton fused kernel.
  cond does not match -> the registry router transparently falls through to
  the original aten CUDA kernel, so validation, the per-group cuBLAS fallback
  and all error semantics stay exactly native (including the sm90-only gate
  that rejects unsupported FP8 shapes on this device).

Large shapes remain eligible for Triton. Measured slower BF16 shapes fall
back to cuBLAS in both this layer and ACTLIZE. Other misses retain native
routing, including the ACTLIZE BF16 path.

Registration is gated on the PPU environment marker (torch.cuda.USE_PPU,
set from PPU_SDK) and triton DSL availability; no CUDA-initializing API is
called at import time. Tuned configs: grouped_gemm_tuning_report.md
(final_verify round); key = (kind, G, capacity, N, K), capacity is host-known
so no D2H is introduced. fp16 reuses the bf16 table (same datapath width).
"""

import logging

import torch

from ... import triton_utils as tu


log = logging.getLogger(__name__)

_BF16_CUBLAS_SHAPES = frozenset({(8, 4096, 4096, 1536)})

_CFG = {
    ("bf16", 8, 976, 2304, 768):   dict(BLOCK_M=64,  BLOCK_N=256, BLOCK_K=64, GROUP_M=8, num_warps=8, num_stages=3, CTAS_PER_SM=2),
    ("bf16", 8, 4112, 2304, 768):  dict(BLOCK_M=128, BLOCK_N=128, BLOCK_K=64, GROUP_M=1, num_warps=8, num_stages=3, CTAS_PER_SM=2),
    ("bf16", 16, 3040, 2048, 1024): dict(BLOCK_M=128, BLOCK_N=128, BLOCK_K=64, GROUP_M=8, num_warps=8, num_stages=4, CTAS_PER_SM=2),
    ("fp8", 8, 976, 2304, 768):    dict(BLOCK_M=64,  BLOCK_N=256, BLOCK_K=64, GROUP_M=1, num_warps=8, num_stages=5, CTAS_PER_SM=2, fp8_native_dot=True),
    ("fp8", 8, 4112, 2304, 768):   dict(BLOCK_M=128, BLOCK_N=256, BLOCK_K=32, GROUP_M=8, num_warps=8, num_stages=4, CTAS_PER_SM=2, fp8_native_dot=True),
    ("fp8", 8, 4096, 4096, 1536):  dict(BLOCK_M=128, BLOCK_N=256, BLOCK_K=64, GROUP_M=8, num_warps=8, num_stages=4, CTAS_PER_SM=2, fp8_native_dot=True),
}


def _pick_config(kind: str, G: int, cap: int, N: int, K: int) -> dict:
    cfg = _CFG.get((kind, G, cap, N, K))
    if cfg is not None:
        return cfg
    if kind == "fp16":
        cfg = _CFG.get(("bf16", G, cap, N, K))
        if cfg is not None:
            return cfg
    # heuristic for unseen shapes
    if kind == "fp8":
        if cap < 1500:
            return dict(BLOCK_M=64, BLOCK_N=256, BLOCK_K=64, GROUP_M=1,
                        num_warps=8, num_stages=5, CTAS_PER_SM=2, fp8_native_dot=True)
        return dict(BLOCK_M=128, BLOCK_N=256, BLOCK_K=64, GROUP_M=8,
                    num_warps=8, num_stages=4, CTAS_PER_SM=2, fp8_native_dot=True)
    if cap < 1500:
        return dict(BLOCK_M=64, BLOCK_N=256, BLOCK_K=64, GROUP_M=8,
                    num_warps=8, num_stages=3, CTAS_PER_SM=2)
    return dict(BLOCK_M=128, BLOCK_N=128, BLOCK_K=64, GROUP_M=8,
                num_warps=8, num_stages=4, CTAS_PER_SM=2)


def _make_out(M: int, N: int, dtype: torch.dtype, device) -> torch.Tensor:
    # mirrors create_grouped_gemm_output_tensor (2d x 3d): padded row stride
    align = 16 // (torch.finfo(dtype).bits // 8)
    padded = (N + align - 1) // align * align
    return torch.empty_strided((M, N), (padded, 1), dtype=dtype, device=device)


def _is_ppu_sm89(device: torch.device) -> bool:
    # call-time check (CUDA already initialized); cached by torch.
    props = torch.cuda.get_device_properties(device)
    return (props.major, props.minor) == (8, 9)


def _grouped_mm_cond(mat_a, mat_b, offs=None, bias=None, out_dtype=None) -> bool:
    if offs is None:
        return False
    tensors = (mat_a, mat_b, offs)
    if any(not t.is_cuda or t.device != mat_a.device for t in tensors):
        return False
    if bias is not None:
        return False
    if mat_a.dtype not in (torch.bfloat16, torch.float16):
        return False
    if mat_b.dtype != mat_a.dtype:
        return False
    if mat_a.dim() != 2 or mat_b.dim() != 3:
        return False
    if mat_a.size(0) == 0 or mat_b.size(0) == 0:
        return False
    if offs is None or offs.dim() != 1 or offs.dtype != torch.int32:
        return False
    if not offs.is_cuda or not offs.is_contiguous():
        return False
    if offs.size(0) != mat_b.size(0):
        return False
    if mat_a.stride(1) != 1:
        return False
    K, N = mat_a.size(1), mat_b.size(2)
    if mat_a.size(1) != mat_b.size(1):
        return False
    if K <= 0 or N <= 0 or K % 16 != 0 or N % 16 != 0:
        return False
    if out_dtype is not None and out_dtype != mat_a.dtype:
        return False
    if mat_a.dtype == torch.bfloat16 and (
        mat_b.size(0), mat_a.size(0), N, K
    ) in _BF16_CUBLAS_SHAPES:
        return False
    return _is_ppu_sm89(mat_a.device)


def _grouped_mm_impl(mat_a, mat_b, offs=None, bias=None, out_dtype=None):
    # lazy import: no triton/DSL import at registration time
    from .triton_kernels import grouped_mm_triton

    M, K = mat_a.shape
    G, _, N = mat_b.shape
    od = out_dtype if out_dtype is not None else mat_a.dtype
    out = _make_out(M, N, od, mat_a.device)
    kind = "bf16" if mat_a.dtype == torch.bfloat16 else "fp16"
    cfg = _pick_config(kind, G, M, N, K)
    return grouped_mm_triton(mat_a, mat_b, offs, out=out, **cfg)


def _scaled_grouped_mm_cond(mat_a, mat_b, scale_a, scale_b, offs=None, bias=None,
                            scale_result=None, out_dtype=None, use_fast_accum=False) -> bool:
    if offs is None:
        return False
    tensors = (mat_a, mat_b, offs, scale_a, scale_b)
    if any(not t.is_cuda or t.device != mat_a.device for t in tensors):
        return False
    if mat_a.dtype != torch.float8_e4m3fn or mat_b.dtype != torch.float8_e4m3fn:
        return False
    if mat_a.dim() != 2 or mat_b.dim() != 3:
        return False
    if mat_a.size(0) == 0 or mat_b.size(0) == 0:
        return False
    if offs is None or offs.dim() != 1 or offs.dtype != torch.int32:
        return False
    if not offs.is_cuda or not offs.is_contiguous():
        return False
    if offs.size(0) != mat_b.size(0):
        return False
    if scale_a.dtype != torch.float32 or scale_b.dtype != torch.float32:
        return False
    if scale_a.dim() != 1 or not scale_a.is_contiguous():
        return False
    if scale_a.size(0) != mat_a.size(0):
        return False
    if scale_b.dim() != 2 or scale_b.stride(1) != 1:
        return False
    if scale_b.size(0) != mat_b.size(0) or scale_b.size(1) != mat_b.size(2):
        return False
    if bias is not None or scale_result is not None:
        return False
    if out_dtype is not None and out_dtype != torch.bfloat16:
        return False
    if mat_a.stride(1) != 1:
        return False
    if mat_a.size(1) != mat_b.size(1):
        return False
    K, N = mat_a.size(1), mat_b.size(2)
    if K <= 0 or N <= 0 or K % 16 != 0 or N % 16 != 0:
        return False
    return _is_ppu_sm89(mat_a.device)


def _scaled_grouped_mm_impl(mat_a, mat_b, scale_a, scale_b, offs=None, bias=None,
                            scale_result=None, out_dtype=None, use_fast_accum=False):
    from .triton_kernels import grouped_mm_triton

    M, K = mat_a.shape
    G, _, N = mat_b.shape
    out = _make_out(M, N, torch.bfloat16, mat_a.device)
    cfg = _pick_config("fp8", G, M, N, K)
    return grouped_mm_triton(mat_a, mat_b, offs, scale_a=scale_a, scale_b=scale_b,
                             out=out, **cfg)


def register_to_dispatch() -> None:
    # PPU-only: torch.cuda.USE_PPU is the repo's existing env-based PPU marker
    # (torch/cuda/__init__.py, from PPU_SDK); reading it does not init CUDA.
    if not getattr(torch.cuda, "USE_PPU", False):
        return
    tu.register_op_override(
        "aten",
        "_grouped_mm",
        "CUDA",
        cond=_grouped_mm_cond,
        impl=_grouped_mm_impl,
    )
    tu.register_op_override(
        "aten",
        "_scaled_grouped_mm",
        "CUDA",
        cond=_scaled_grouped_mm_cond,
        impl=_scaled_grouped_mm_impl,
    )
    log.info("PPU sm89 grouped_mm Triton overrides registered")