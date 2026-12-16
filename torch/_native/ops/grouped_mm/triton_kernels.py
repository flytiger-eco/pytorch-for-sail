"""Triton persistent grouped GEMM (zero-D2H) for PPU sm8.9, 2d x 3d with offs.

v2: globally flattened tile space (load-balanced across groups), device-side offs
reads only, single kernel, no prepare kernel / no host sync.
v3: BF16 / FP16 / FP8(e4m3) inputs; output dtype follows out (bf16/fp16);
FP8 rowwise scaling (upcast or native fp8 dot).
Tunable: BLOCK_M/N/K, GROUP_M swizzle, num_warps, num_stages, CTAS_PER_SM.

Imported lazily by impl.py on first matching call (no DSL import at
registration time, per torch/_native/README.md).
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _gg_kernel(
    a_ptr, b_ptr, c_ptr, offs_ptr,
    sa_ptr, sb_ptr,
    G, N, K,
    stride_am, stride_ak,
    stride_bg, stride_bk, stride_bn,
    stride_cm, stride_cn,
    stride_sbg,
    IS_FP8: tl.constexpr, FP8_DOT: tl.constexpr,
    EVEN_K: tl.constexpr, EVEN_N: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr, NUM_PROGS: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_n = tl.cdiv(N, BLOCK_N)

    # total tiles across all groups (scalar scan, offs cached in L1)
    total = 0
    start = 0
    for g in range(G):
        end = tl.load(offs_ptr + g)
        total += tl.cdiv(end - start, BLOCK_M) * num_pid_n
        start = end

    for t in range(pid, total, NUM_PROGS):
        # locate group for global tile id t
        acc_tiles = 0
        start = 0
        g_sel = 0
        local = 0
        m_start = 0
        m_end = 0
        for g in range(G):
            end = tl.load(offs_ptr + g)
            tg = tl.cdiv(end - start, BLOCK_M) * num_pid_n
            if (acc_tiles <= t) and (t < acc_tiles + tg):
                g_sel = g
                local = t - acc_tiles
                m_start = start
                m_end = end
            acc_tiles += tg
            start = end

        num_pid_m = tl.cdiv(m_end - m_start, BLOCK_M)
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = local // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + (local % group_size_m)
        pid_n = (local % num_pid_in_group) // group_size_m

        rm = m_start + pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        rk = tl.arange(0, BLOCK_K)
        g64 = g_sel.to(tl.int64)
        rm64 = rm.to(tl.int64)
        a_ptrs = a_ptr + rm64[:, None] * stride_am + rk[None, :] * stride_ak
        b_ptrs = b_ptr + g64 * stride_bg + rk[:, None] * stride_bk + rn[None, :] * stride_bn
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        m_mask = rm[:, None] < m_end
        n_mask = rn < N
        for _k in range(0, K, BLOCK_K):
            if EVEN_K:
                a = tl.load(a_ptrs, mask=m_mask, other=0.0)
                if EVEN_N:
                    b = tl.load(b_ptrs)
                else:
                    b = tl.load(b_ptrs, mask=n_mask[None, :], other=0.0)
            else:
                k_mask = _k + rk < K
                a = tl.load(a_ptrs, mask=m_mask & k_mask[None, :], other=0.0)
                if EVEN_N:
                    b = tl.load(b_ptrs, mask=k_mask[:, None], other=0.0)
                else:
                    b = tl.load(b_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0.0)
            if IS_FP8:
                if FP8_DOT:
                    acc = tl.dot(a, b, acc)
                else:
                    acc = tl.dot(a.to(tl.bfloat16), b.to(tl.bfloat16), acc)
            else:
                acc = tl.dot(a, b, acc)
            a_ptrs += BLOCK_K * stride_ak
            b_ptrs += BLOCK_K * stride_bk
        if IS_FP8:
            sa = tl.load(sa_ptr + rm64, mask=rm < m_end, other=0.0)
            if EVEN_N:
                sb = tl.load(sb_ptr + g64 * stride_sbg + rn)
            else:
                sb = tl.load(sb_ptr + g64 * stride_sbg + rn, mask=n_mask, other=0.0)
            acc = acc * sa[:, None] * sb[None, :]
        c = acc.to(c_ptr.dtype.element_ty)
        c_ptrs = c_ptr + rm64[:, None] * stride_cm + rn[None, :] * stride_cn
        if EVEN_N:
            tl.store(c_ptrs, c, mask=m_mask)
        else:
            tl.store(c_ptrs, c, mask=m_mask & n_mask[None, :])


def grouped_mm_triton(a, b, offs, scale_a=None, scale_b=None,
                      BLOCK_M=64, BLOCK_N=128, BLOCK_K=64, GROUP_M=8,
                      num_warps=4, num_stages=3, CTAS_PER_SM=1, fp8_native_dot=False,
                      out=None):
    """a: [capacity, K] bf16/fp16/fp8 row-major; b: [G, K, N] (any layout);
    offs: int32 cumsum ends. out: optional preallocated [capacity, N] bf16/fp16."""
    assert a.dim() == 2 and b.dim() == 3
    cap, K = a.shape
    G, Kb, N = b.shape
    assert Kb == K
    if out is None:
        out_dtype = torch.bfloat16 if a.dtype != torch.float16 else torch.float16
        out = torch.empty((cap, N), device=a.device, dtype=out_dtype)
    num_sms = torch.cuda.get_device_properties(a.device).multi_processor_count
    num_progs = num_sms * CTAS_PER_SM
    is_fp8 = a.dtype == torch.float8_e4m3fn
    dummy = a
    sb_stride = scale_b.stride(0) if scale_b is not None else 0
    with torch.cuda.device(a.device):
        _gg_kernel[(num_progs,)](
            a, b, out, offs,
            scale_a if scale_a is not None else dummy,
            scale_b if scale_b is not None else dummy,
            G, N, K,
            a.stride(0), a.stride(1),
            b.stride(0), b.stride(1), b.stride(2),
            out.stride(0), out.stride(1),
            sb_stride,
            IS_FP8=is_fp8, FP8_DOT=(is_fp8 and fp8_native_dot),
            EVEN_K=(K % BLOCK_K == 0), EVEN_N=(N % BLOCK_N == 0),
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            GROUP_M=GROUP_M, NUM_PROGS=num_progs,
            num_warps=num_warps, num_stages=num_stages,
        )
    return out