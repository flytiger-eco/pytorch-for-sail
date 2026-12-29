"""Tests for the PPU CUTLASS3 mem_efficient_attention backend (cutlass3/).

Covers the M1/M2 scope:
  T1: forward numerical checks (f16/bf16, head_dim {32,64,96,128}, causal
      TopLeft/BottomRight, attn_bias with broadcast strides, varlen 1MHK with
      cu_seqlens, LSE padding contract).
  T2: backward numerical checks (dQ/dK/dV vs float64 reference, bias, varlen,
      shared_storage_dqdkdv, autograd through the efficient attention op).
  T3: SDPA integration (EFFICIENT_ATTENTION forward+backward vs MATH, nested
      tensor SDPA, end-to-end training step).
  T4: dropout (philox contract vs bit-exact Python reference, seed/offset
      determinism, fwd/bwd recomputation consistency, p=0/p=1 edges).
  T5: M2 feature/edge coverage: window_size (local mask), seqlen_k (varlen),
      head_dim 8/16/160/192/224/256 and >256 error, f32 (forward+backward,
      including head dims that are padded up to the next instantiation),
      num_splits_key, bias_requires_grad (grad_bias), deterministic mode,
      CUDA graph capture seed/offset contract.
  T6: multi-device guard (needs >=2 devices): every tensor handed to the
      kernels must share query's device; cross-device inputs are rejected
      (philox seed/offset only inside CUDA graph capture, where the kernel
      dereferences them; outside capture they live on CPU by contract).

The tests set SDPA_BACKEND_MEM_EFFI_CE / PPU_SDPA_BACKEND_MEM_EFFI_CE=1 so the
PPU SDPA dispatch uses the cutlass3 origin entry points on 810E.
"""

import contextlib
import itertools
import math
import os
import unittest
import warnings

import torch

os.environ.setdefault("SDPA_BACKEND_MEM_EFFI_CE", "1")
os.environ.setdefault("PPU_SDPA_BACKEND_MEM_EFFI_CE", "1")

DEVICE = "cuda"

# Tolerances vs float64 reference (f16/bf16 kernels).
FWD_ATOL = 2.5e-2
LSE_ATOL = 2.5e-2
BWD_ATOL = 6.0e-2
# Native f32 MMA is exact fp32 (not TF32), so tolerances stay tight.
F32_FWD_ATOL = 2.0e-4
F32_LSE_ATOL = 2.0e-4
F32_BWD_ATOL = 5.0e-3

DTYPES = (torch.float16, torch.bfloat16)
HEAD_DIMS = (32, 64, 96, 128)
# 4/12/24/40/112 are not compiled instantiations: the launch pads them up to
# the next one (16/16/32/64/128) and the kernels bound-check columns at runtime.
F32_HEAD_DIMS = (4, 8, 12, 16, 24, 32, 40, 64, 96, 112, 128)
EXT_HEAD_DIMS = (16, 160, 192, 224, 256)

# Reading the varlen metadata (cu_seqlens / seqlen_k) back to the host is a
# synchronous copy on every call, so the kernel validates its content only
# when this variable is set; the host-side checks always run.
VALIDATE_VARLEN_ENV = "PYTORCH_PPU_MEM_EFF_VALIDATE_VARLEN"


@contextlib.contextmanager
def _env_override(name, value):
    """Set `name` to `value` (None removes it) for the duration of the block."""
    saved = os.environ.get(name)
    if value is None:
        os.environ.pop(name, None)
    else:
        os.environ[name] = value
    try:
        yield
    finally:
        if saved is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = saved


def _make_mask(m, n, mask_type, device, window=None):
    row = torch.arange(m, device=device).unsqueeze(1)
    col = torch.arange(n, device=device).unsqueeze(0)
    if mask_type == 1:  # CausalFromTopLeft
        valid = col <= row
    elif mask_type == 2:  # CausalFromBottomRight
        valid = col <= row + (n - m)
    else:
        valid = torch.ones((m, n), dtype=torch.bool, device=device)
    if window is not None and window > 0:
        offset = (n - m) if mask_type == 2 else 0
        valid = valid & (col > row + offset - window)
    return valid


def _ref_forward(q, k, v, bias, mask_type, scale, window=None, z=None):
    # q/k/v: logical [B, M, H, D]; bias: [B, H, M, N]; z: [B, H, M, N].
    qd = q.transpose(1, 2).to(torch.float64)
    kd = k.transpose(1, 2).to(torch.float64)
    vd = v.transpose(1, 2).to(torch.float64)
    s = torch.matmul(qd, kd.transpose(-1, -2)) * scale
    if bias is not None:
        s = s + bias.to(torch.float64)
    _, _, m, n = s.shape
    valid = _make_mask(m, n, mask_type, s.device, window)
    s = s.masked_fill(~valid, float("-inf"))
    lse = torch.logsumexp(s, dim=-1)
    # Rows with no valid key are mapped to lse = 0, P = 0 (kernel contract).
    lse = torch.where(torch.isinf(lse), torch.zeros_like(lse), lse)
    p = torch.exp(s - lse.unsqueeze(-1))
    if z is not None:
        p = p * z.to(torch.float64)
    out = torch.matmul(p, vd)
    return out, lse


def _ref_backward(q, k, v, grad_out, bias, mask_type, scale, window=None,
                  z=None):
    qd = q.transpose(1, 2).to(torch.float64).detach().requires_grad_(True)
    kd = k.transpose(1, 2).to(torch.float64).detach().requires_grad_(True)
    vd = v.transpose(1, 2).to(torch.float64).detach().requires_grad_(True)
    s = torch.matmul(qd, kd.transpose(-1, -2)) * scale
    if bias is not None:
        s = s + bias.to(torch.float64)
    _, _, m, n = s.shape
    valid = _make_mask(m, n, mask_type, s.device, window)
    s = s.masked_fill(~valid, float("-inf"))
    lse = torch.logsumexp(s, dim=-1)
    lse = torch.where(torch.isinf(lse), torch.zeros_like(lse), lse)
    p = torch.exp(s - lse.unsqueeze(-1))
    if z is not None:
        p = p * z.to(torch.float64)
    out = torch.matmul(p, vd)
    go = grad_out.transpose(1, 2).to(torch.float64)
    dq, dk, dv = torch.autograd.grad(out, (qd, kd, vd), go)
    return dq, dk, dv


def _ref_grad_bias(q, k, v, grad_out, bias, mask_type, scale, window=None,
                   z=None):
    """Float64 dS wrt a materialized dense [B, H, M, N] bias (no reduction)."""
    qd = q.transpose(1, 2).to(torch.float64)
    kd = k.transpose(1, 2).to(torch.float64)
    vd = v.transpose(1, 2).to(torch.float64)
    bd = bias.detach().to(torch.float64).contiguous().requires_grad_(True)
    s = torch.matmul(qd, kd.transpose(-1, -2)) * scale + bd
    _, _, m, n = s.shape
    valid = _make_mask(m, n, mask_type, s.device, window)
    s = s.masked_fill(~valid, float("-inf"))
    lse = torch.logsumexp(s, dim=-1)
    lse = torch.where(torch.isinf(lse), torch.zeros_like(lse), lse)
    p = torch.exp(s - lse.unsqueeze(-1))
    if z is not None:
        p = p * z.to(torch.float64)
    out = torch.matmul(p, vd)
    go = grad_out.transpose(1, 2).to(torch.float64)
    (gb,) = torch.autograd.grad(out, (bd,), go)
    return gb


def _dropout_z(seed, offset, b, h, m, n, dropout_p, device,
               stride_m=None, stride_n=None):
    """Reference Z[b, h, m, n] (keep * 1/(1-p) or 0) matching the kernel.

    Follows the xformers / cutlass2 mem_efficient dropout convention that the
    kernel reproduces and that `torch._fill_mem_eff_dropout_mask_` emits:
    element (r, c) of head (bi, hi) is the curand uniform value at linear index
    offset + (bi * h + hi) * stride_m * stride_n + r * stride_n + c, where
    stride_m / stride_n are the max sequence lengths (dense: m/n,
    varlen: max_q/max_k). A head is kept when that value is > dropout_p.
    """
    scale = 1.0 / (1.0 - dropout_p) if dropout_p < 1.0 else 0.0
    z = torch.zeros(b, h, m, n, dtype=torch.float64, device=device)
    stride_m = m if stride_m is None else stride_m
    stride_n = n if stride_n is None else stride_n
    off0 = offset & ((1 << 64) - 1)
    # One head at a time: _fill_mem_eff_dropout_mask_ indexes a dense
    # [B, H, M, N] tensor with strides M/N, so the per-head offset is folded
    # into the stream offset and the head is sliced out of a [1, 1, M, N] tile.
    ru = torch.empty((1, 1, stride_m, stride_n), dtype=torch.float32,
                     device=device)
    for bi in range(b):
        for hi in range(h):
            off_bh = (off0 + (bi * h + hi) * stride_m * stride_n) & (
                (1 << 64) - 1)
            torch._fill_mem_eff_dropout_mask_(ru, dropout_p, seed, off_bh)
            keep = ru[0, 0, :m, :n] > dropout_p
            z[bi, hi] = keep.to(torch.float64) * scale
    return z


def _make_bias(mode, b, h, m, n, dtype):
    if mode == "none":
        return None
    base = torch.randn(b, h, m, n, device=DEVICE, dtype=dtype)
    if mode == "full":
        return base
    if mode == "bcast_b":
        return base[:1].expand(b, h, m, n)
    if mode == "bcast_h":
        return base[:, :1].expand(b, h, m, n)
    if mode == "bcast_m":
        return base[:, :, :1].expand(b, h, m, n)
    if mode == "bcast_bh":
        return base[:1, :1].expand(b, h, m, n)
    raise ValueError(mode)


def _run_forward(q, k, v, bias=None, cu_q=None, cu_k=None, max_q=None, max_k=None,
                 mask_type=0, scale=None, compute_logsumexp=True,
                 dropout_p=0.0, seqlen_k=None, window_size=None):
    return torch.ops.aten._efficient_attention_forward(
        q, k, v, bias, cu_q, cu_k, max_q, max_k, dropout_p, mask_type,
        compute_logsumexp, scale=scale, seqlen_k=seqlen_k,
        window_size=window_size)


def _run_backward(grad_out, q, k, v, bias, out, lse, seed_t, offset_t,
                  cu_q=None, cu_k=None, max_q=0, max_k=0, mask_type=0,
                  scale=None, num_splits_key=None, shared_storage_dqdkdv=False,
                  dropout_p=0.0, bias_requires_grad=False, window_size=None,
                  seqlen_k=None):
    return torch.ops.aten._efficient_attention_backward(
        grad_out, q, k, v, bias, out, cu_q, cu_k, max_q, max_k, lse,
        dropout_p, seed_t, offset_t, mask_type, bias_requires_grad,
        scale=scale, num_splits_key=num_splits_key, window_size=window_size,
        shared_storage_dqdkdv=shared_storage_dqdkdv, seqlen_k=seqlen_k)


class TestMemEffCutlass3Forward(unittest.TestCase):
    def _check_forward(self, dtype, head_dim, b, h, m, n, mask_type, bias=None,
                       compute_logsumexp=True):
        torch.manual_seed(0)
        scale = 1.0 / math.sqrt(head_dim)
        q = torch.randn(b, m, h, head_dim, device=DEVICE, dtype=dtype)
        k = torch.randn(b, n, h, head_dim, device=DEVICE, dtype=dtype)
        v = torch.randn(b, n, h, head_dim, device=DEVICE, dtype=dtype)
        out, lse, seed_t, offset_t, mq, mk = _run_forward(
            q, k, v, bias, None, None, None, None, mask_type, scale,
            compute_logsumexp)
        torch.cuda.synchronize()
        tag = (f"dtype={dtype} D={head_dim} shape={(b, h, m, n)} "
               f"mask={mask_type} lse={compute_logsumexp}")
        self.assertEqual(int(mq), m, tag)
        self.assertEqual(int(mk), n, tag)
        lse_dim = ((m + 31) // 32) * 32 if compute_logsumexp else 0
        self.assertEqual(tuple(lse.shape), (b, h, lse_dim), tag)
        self.assertEqual(lse.dtype, torch.float32, tag)
        if not compute_logsumexp:
            return
        ref_out, ref_lse = _ref_forward(q, k, v, bias, mask_type, scale)
        got_out = out.transpose(1, 2).to(torch.float64)
        out_err = (got_out - ref_out).abs().max().item()
        self.assertLessEqual(out_err, FWD_ATOL, f"{tag} out_err={out_err}")
        lse_err = (lse[:, :, :m].to(torch.float64) - ref_lse).abs().max().item()
        self.assertLessEqual(lse_err, LSE_ATOL, f"{tag} lse_err={lse_err}")
        pad = lse[:, :, m:]
        if pad.numel() > 0:
            self.assertTrue(
                bool(torch.isposinf(pad).all().item()),
                f"{tag} LSE padding must be +inf")

    def test_forward_no_bias(self):
        shapes = [(1, 2, 17, 17), (1, 2, 65, 97), (2, 2, 128, 64),
                  (1, 1, 127, 256)]
        for dtype, head_dim, shape, mask_type in itertools.product(
                DTYPES, HEAD_DIMS, shapes, (0, 1, 2)):
            b, h, m, n = shape
            with self.subTest(dtype=dtype, D=head_dim, shape=shape,
                              mask=mask_type):
                self._check_forward(dtype, head_dim, b, h, m, n, mask_type)

    def test_forward_edge_sizes(self):
        # M=1/N=1, non-aligned M/N, and all-masked rows for BottomRight when
        # M > N.
        for dtype, head_dim in itertools.product(DTYPES, HEAD_DIMS):
            for b, h, m, n, mask_type in [
                (1, 1, 1, 1, 0),
                (1, 1, 1, 1, 1),
                (1, 2, 96, 48, 2),
                (2, 1, 33, 129, 2),
            ]:
                with self.subTest(dtype=dtype, D=head_dim, m=m, n=n,
                                  mask=mask_type):
                    self._check_forward(dtype, head_dim, b, h, m, n, mask_type)

    def test_forward_compute_logsumexp_false(self):
        for dtype, head_dim in itertools.product(DTYPES, HEAD_DIMS):
            with self.subTest(dtype=dtype, D=head_dim):
                self._check_forward(
                    dtype, head_dim, 1, 2, 65, 97, 1, compute_logsumexp=False)

    def test_forward_bias(self):
        shapes = [(1, 2, 65, 97), (2, 1, 128, 64)]
        bias_modes = ("full", "bcast_b", "bcast_h", "bcast_m", "bcast_bh")
        for dtype, head_dim, shape, mask_type, mode in itertools.product(
                DTYPES, HEAD_DIMS, shapes, (0, 1, 2), bias_modes):
            b, h, m, n = shape
            torch.manual_seed(7)
            bias = _make_bias(mode, b, h, m, n, dtype)
            with self.subTest(dtype=dtype, D=head_dim, shape=shape,
                              mask=mask_type, bias=mode):
                self._check_forward(dtype, head_dim, b, h, m, n, mask_type,
                                    bias=bias)

    def test_forward_bias_zero_stride_last_dim_rejected(self):
        b, h, m, n, d = 1, 2, 33, 33, 64
        q = torch.randn(b, m, h, d, device=DEVICE, dtype=torch.float16)
        k = torch.randn(b, n, h, d, device=DEVICE, dtype=torch.float16)
        v = torch.randn(b, n, h, d, device=DEVICE, dtype=torch.float16)
        # broadcast along the last dimension -> stride(3) == 0
        bias = torch.randn(b, h, m, 1, device=DEVICE,
                           dtype=torch.float16).expand(b, h, m, n)
        with self.assertRaises(RuntimeError):
            _run_forward(q, k, v, bias)

    def test_forward_varlen(self):
        lens_q = [17, 65, 33]
        lens_k = [31, 65, 127]
        h = 2
        b = len(lens_q)
        max_q, max_k = max(lens_q), max(lens_k)
        cu_q = torch.tensor([0] + list(itertools.accumulate(lens_q)),
                            dtype=torch.int32, device=DEVICE)
        cu_k = torch.tensor([0] + list(itertools.accumulate(lens_k)),
                            dtype=torch.int32, device=DEVICE)
        lse_dim = ((max_q + 31) // 32) * 32
        for dtype, head_dim, mask_type in itertools.product(
                DTYPES, HEAD_DIMS, (0, 1, 2)):
            torch.manual_seed(3)
            scale = 1.0 / math.sqrt(head_dim)
            q = torch.randn(1, sum(lens_q), h, head_dim, device=DEVICE,
                            dtype=dtype)
            k = torch.randn(1, sum(lens_k), h, head_dim, device=DEVICE,
                            dtype=dtype)
            v = torch.randn(1, sum(lens_k), h, head_dim, device=DEVICE,
                            dtype=dtype)
            out, lse, seed_t, offset_t, mq, mk = _run_forward(
                q, k, v, None, cu_q, cu_k, max_q, max_k, mask_type, scale)
            torch.cuda.synchronize()
            tag = f"varlen dtype={dtype} D={head_dim} mask={mask_type}"
            self.assertEqual(int(mq), max_q, tag)
            self.assertEqual(int(mk), max_k, tag)
            self.assertEqual(tuple(lse.shape), (b, h, lse_dim), tag)
            for bi in range(b):
                qs, qe = int(cu_q[bi]), int(cu_q[bi + 1])
                ks, ke = int(cu_k[bi]), int(cu_k[bi + 1])
                qb, kb, vb = q[:, qs:qe], k[:, ks:ke], v[:, ks:ke]
                ref_out, ref_lse = _ref_forward(qb, kb, vb, None, mask_type,
                                                scale)
                got_out = out[:, qs:qe].transpose(1, 2).to(torch.float64)
                out_err = (got_out - ref_out).abs().max().item()
                self.assertLessEqual(
                    out_err, FWD_ATOL, f"{tag} batch={bi} out_err={out_err}")
                rows = qe - qs
                lse_err = (
                    lse[bi, :, :rows].to(torch.float64) - ref_lse
                ).abs().max().item()
                self.assertLessEqual(
                    lse_err, LSE_ATOL, f"{tag} batch={bi} lse_err={lse_err}")
                if rows < lse_dim:
                    self.assertTrue(
                        bool(torch.isposinf(lse[bi, :, rows:]).all().item()),
                        f"{tag} batch={bi} LSE padding must be +inf")

    def test_forward_unsupported_gates(self):
        torch.manual_seed(0)
        b, h, m, n, d = 1, 2, 33, 33, 64
        q = torch.randn(b, m, h, d, device=DEVICE, dtype=torch.float16)
        k = torch.randn(b, n, h, d, device=DEVICE, dtype=torch.float16)
        v = torch.randn(b, n, h, d, device=DEVICE, dtype=torch.float16)

        def qkv_rand(dim, dtype=torch.float16):
            qq = torch.randn(b, m, h, dim, device=DEVICE, dtype=dtype)
            kk = torch.randn(b, n, h, dim, device=DEVICE, dtype=dtype)
            vv = torch.randn(b, n, h, dim, device=DEVICE, dtype=dtype)
            return qq, kk, vv

        # head_dim limits / whitelist
        q264, k264, v264 = qkv_rand(264)
        with self.assertRaisesRegex(RuntimeError, "<= 256"):
            _run_forward(q264, k264, v264)
        q48, k48, v48 = qkv_rand(48)
        with self.assertRaisesRegex(RuntimeError, "is not supported"):
            _run_forward(q48, k48, v48)
        q264f, k264f, v264f = qkv_rand(264, torch.float32)
        with self.assertRaisesRegex(RuntimeError, "<= 128"):
            _run_forward(q264f, k264f, v264f)
        q160f, k160f, v160f = qkv_rand(160, torch.float32)
        with self.assertRaisesRegex(RuntimeError, "<= 128"):
            _run_forward(q160f, k160f, v160f)
        # f32: any multiple of 4 up to 128 is accepted (padded dispatch), but
        # the alignment and upper bound still apply.
        q6f, k6f, v6f = qkv_rand(6, torch.float32)
        with self.assertRaisesRegex(RuntimeError, "positive multiple of 4"):
            _run_forward(q6f, k6f, v6f)
        q132f, k132f, v132f = qkv_rand(132, torch.float32)
        with self.assertRaisesRegex(RuntimeError, "<= 128"):
            _run_forward(q132f, k132f, v132f)
        q160, k160, v160 = qkv_rand(160)
        with self.assertRaisesRegex(
                RuntimeError, "only float16, bfloat16 and float32"):
            _run_forward(q160.double(), k160.double(), v160.double())

        # head_dim != head_dim_v
        v32 = torch.randn(b, n, h, 32, device=DEVICE, dtype=torch.float16)
        with self.assertRaisesRegex(RuntimeError, "head_dim and head_dim_v"):
            _run_forward(q, k, v32)

        # invalid mask / dropout / window combinations
        with self.assertRaisesRegex(RuntimeError, "custom_mask_type"):
            _run_forward(q, k, v, mask_type=3)
        with self.assertRaisesRegex(RuntimeError, "dropout_prob"):
            _run_forward(q, k, v, dropout_p=-0.1)
        with self.assertRaisesRegex(RuntimeError, "dropout_prob"):
            _run_forward(q, k, v, dropout_p=1.5)
        with self.assertRaisesRegex(RuntimeError, "custom_mask_type not supported"):
            _run_forward(q, k, v, mask_type=0, window_size=4)

        # seqlen_k dtype must be int32 (int64 rejected)
        seqlen_k64 = torch.tensor([n], dtype=torch.int64, device=DEVICE)
        with self.assertRaises(RuntimeError):
            _run_forward(q, k, v, seqlen_k=seqlen_k64)

        # varlen + bias
        cu_q = torch.tensor([0, m], dtype=torch.int32, device=DEVICE)
        cu_k = torch.tensor([0, n], dtype=torch.int32, device=DEVICE)
        bias = torch.randn(b, h, m, n, device=DEVICE, dtype=torch.float16)
        with self.assertRaisesRegex(RuntimeError, "cu_seqlens \\+ attention bias"):
            _run_forward(q, k, v, bias, cu_q, cu_k, m, n, 0)

        # bias shape / dtype checks
        with self.assertRaisesRegex(RuntimeError, "seqlenKV dimension"):
            _run_forward(q, k, v, torch.randn(
                b, h, m, n + 1, device=DEVICE, dtype=torch.float16))
        with self.assertRaisesRegex(RuntimeError, "invalid dtype for bias"):
            _run_forward(q, k, v, torch.randn(
                b, h, m, n, device=DEVICE, dtype=torch.bfloat16))


class TestMemEffCutlass3Backward(unittest.TestCase):
    def _check_backward(self, dtype, head_dim, b, h, m, n, mask_type,
                        bias=None, shared_storage_dqdkdv=False):
        torch.manual_seed(11)
        scale = 1.0 / math.sqrt(head_dim)
        q = torch.randn(b, m, h, head_dim, device=DEVICE, dtype=dtype)
        k = torch.randn(b, n, h, head_dim, device=DEVICE, dtype=dtype)
        v = torch.randn(b, n, h, head_dim, device=DEVICE, dtype=dtype)
        out, lse, seed_t, offset_t, _, _ = _run_forward(
            q, k, v, bias, None, None, None, None, mask_type, scale)
        grad_out = torch.randn_like(out)
        dq, dk, dv, db = _run_backward(
            grad_out, q, k, v, bias, out, lse, seed_t, offset_t,
            None, None, m, n, mask_type, scale,
            shared_storage_dqdkdv=shared_storage_dqdkdv)
        torch.cuda.synchronize()
        tag = (f"dtype={dtype} D={head_dim} shape={(b, h, m, n)} "
               f"mask={mask_type} shared={shared_storage_dqdkdv}")
        self.assertTrue(db is None or not db.defined(), tag)
        ref_dq, ref_dk, ref_dv = _ref_backward(q, k, v, grad_out, bias,
                                               mask_type, scale)
        for name, got, ref in (("dq", dq, ref_dq), ("dk", dk, ref_dk),
                               ("dv", dv, ref_dv)):
            got_d = got.transpose(1, 2).to(torch.float64)
            err = (got_d - ref).abs().max().item()
            self.assertLessEqual(err, BWD_ATOL, f"{tag} {name}_err={err}")
        return dq, dk, dv

    def test_backward_no_bias(self):
        shapes = [(1, 2, 65, 97), (1, 1, 128, 128), (1, 2, 96, 48),
                  (2, 1, 33, 33)]
        for dtype, head_dim, shape, mask_type in itertools.product(
                DTYPES, HEAD_DIMS, shapes, (0, 1, 2)):
            b, h, m, n = shape
            with self.subTest(dtype=dtype, D=head_dim, shape=shape,
                              mask=mask_type):
                self._check_backward(dtype, head_dim, b, h, m, n, mask_type)

    def test_backward_bias(self):
        b, h, m, n = 1, 2, 65, 97
        for dtype, head_dim, mask_type, mode in itertools.product(
                DTYPES, HEAD_DIMS, (0, 1), ("full", "bcast_b", "bcast_m",
                                            "bcast_h", "bcast_bh")):
            torch.manual_seed(13)
            bias = _make_bias(mode, b, h, m, n, dtype)
            with self.subTest(dtype=dtype, D=head_dim, mask=mask_type,
                              bias=mode):
                self._check_backward(dtype, head_dim, b, h, m, n, mask_type,
                                     bias=bias)

    def test_backward_shared_storage_dqdkdv(self):
        b, h, m, n = 2, 2, 65, 65
        for dtype, head_dim, mask_type in itertools.product(
                DTYPES, HEAD_DIMS, (0, 1)):
            torch.manual_seed(17)
            scale = 1.0 / math.sqrt(head_dim)
            q = torch.randn(b, m, h, head_dim, device=DEVICE, dtype=dtype)
            k = torch.randn(b, n, h, head_dim, device=DEVICE, dtype=dtype)
            v = torch.randn(b, n, h, head_dim, device=DEVICE, dtype=dtype)
            out, lse, seed_t, offset_t, _, _ = _run_forward(
                q, k, v, None, None, None, None, None, mask_type, scale)
            grad_out = torch.randn_like(out)
            dq0, dk0, dv0, _ = _run_backward(
                grad_out, q, k, v, None, out, lse, seed_t, offset_t,
                None, None, m, n, mask_type, scale)
            dq1, dk1, dv1, _ = _run_backward(
                grad_out, q, k, v, None, out, lse, seed_t, offset_t,
                None, None, m, n, mask_type, scale,
                shared_storage_dqdkdv=True)
            torch.cuda.synchronize()
            tag = f"shared dtype={dtype} D={head_dim} mask={mask_type}"
            self.assertEqual(
                dq1.untyped_storage().data_ptr(),
                dk1.untyped_storage().data_ptr(), tag)
            self.assertEqual(
                dq1.untyped_storage().data_ptr(),
                dv1.untyped_storage().data_ptr(), tag)
            self.assertEqual(dq1.stride(1), 3 * h * head_dim, tag)
            for a, b_ in ((dq0, dq1), (dk0, dk1), (dv0, dv1)):
                err = (a.float() - b_.float()).abs().max().item()
                self.assertEqual(err, 0.0, f"{tag} err={err}")

    def test_backward_varlen(self):
        lens_q = [17, 65, 33]
        lens_k = [31, 65, 127]
        h = 2
        b = len(lens_q)
        max_q, max_k = max(lens_q), max(lens_k)
        cu_q = torch.tensor([0] + list(itertools.accumulate(lens_q)),
                            dtype=torch.int32, device=DEVICE)
        cu_k = torch.tensor([0] + list(itertools.accumulate(lens_k)),
                            dtype=torch.int32, device=DEVICE)
        for dtype, head_dim, mask_type in itertools.product(
                DTYPES, HEAD_DIMS, (0, 1, 2)):
            torch.manual_seed(19)
            scale = 1.0 / math.sqrt(head_dim)
            q = torch.randn(1, sum(lens_q), h, head_dim, device=DEVICE,
                            dtype=dtype)
            k = torch.randn(1, sum(lens_k), h, head_dim, device=DEVICE,
                            dtype=dtype)
            v = torch.randn(1, sum(lens_k), h, head_dim, device=DEVICE,
                            dtype=dtype)
            out, lse, seed_t, offset_t, _, _ = _run_forward(
                q, k, v, None, cu_q, cu_k, max_q, max_k, mask_type, scale)
            grad_out = torch.randn_like(out)
            dq, dk, dv, db = _run_backward(
                grad_out, q, k, v, None, out, lse, seed_t, offset_t,
                cu_q, cu_k, max_q, max_k, mask_type, scale)
            torch.cuda.synchronize()
            tag = f"varlen dtype={dtype} D={head_dim} mask={mask_type}"
            self.assertTrue(db is None or not db.defined(), tag)
            for bi in range(b):
                qs, qe = int(cu_q[bi]), int(cu_q[bi + 1])
                ks, ke = int(cu_k[bi]), int(cu_k[bi + 1])
                qb, kb, vb = q[:, qs:qe], k[:, ks:ke], v[:, ks:ke]
                gob = grad_out[:, qs:qe]
                ref_dq, ref_dk, ref_dv = _ref_backward(
                    qb, kb, vb, gob, None, mask_type, scale)
                for name, got, ref, s, e in (
                        ("dq", dq[:, qs:qe], ref_dq, qs, qe),
                        ("dk", dk[:, ks:ke], ref_dk, ks, ke),
                        ("dv", dv[:, ks:ke], ref_dv, ks, ke)):
                    err = (
                        got.transpose(1, 2).to(torch.float64) - ref
                    ).abs().max().item()
                    self.assertLessEqual(
                        err, BWD_ATOL,
                        f"{tag} batch={bi} {name}_err={err}")

    def test_backward_num_splits_key_1_matches_default(self):
        b, h, m, n, d = 1, 2, 65, 65, 64
        for dtype in DTYPES:
            torch.manual_seed(23)
            scale = 1.0 / math.sqrt(d)
            q = torch.randn(b, m, h, d, device=DEVICE, dtype=dtype)
            k = torch.randn(b, n, h, d, device=DEVICE, dtype=dtype)
            v = torch.randn(b, n, h, d, device=DEVICE, dtype=dtype)
            out, lse, seed_t, offset_t, _, _ = _run_forward(
                q, k, v, None, None, None, None, None, 0, scale)
            grad_out = torch.randn_like(out)
            a = _run_backward(grad_out, q, k, v, None, out, lse, seed_t,
                              offset_t, None, None, m, n, 0, scale)
            b_ = _run_backward(grad_out, q, k, v, None, out, lse, seed_t,
                               offset_t, None, None, m, n, 0, scale,
                               num_splits_key=1)
            torch.cuda.synchronize()
            for x, y in zip(a[:3], b_[:3]):
                self.assertTrue(torch.equal(x, y), f"{dtype}")

    def test_backward_unsupported_gates(self):
        b, h, m, n, d = 1, 2, 33, 33, 64
        torch.manual_seed(0)
        q = torch.randn(b, m, h, d, device=DEVICE, dtype=torch.float16)
        k = torch.randn(b, n, h, d, device=DEVICE, dtype=torch.float16)
        v = torch.randn(b, n, h, d, device=DEVICE, dtype=torch.float16)
        out, lse, seed_t, offset_t, _, _ = _run_forward(q, k, v)
        grad_out = torch.randn_like(out)
        bias = torch.randn(b, h, m, n, device=DEVICE, dtype=torch.float16)

        # head_dim limits / whitelist
        for dim, dtype, pattern in (
                (264, torch.float16, "<= 256"),
                (48, torch.float16, "is not supported"),
                (264, torch.float32, "<= 128"),
                (160, torch.float32, "<= 128")):
            torch.manual_seed(1)
            qq = torch.randn(b, m, h, dim, device=DEVICE, dtype=dtype)
            kk = torch.randn(b, n, h, dim, device=DEVICE, dtype=dtype)
            vv = torch.randn(b, n, h, dim, device=DEVICE, dtype=dtype)
            oo = torch.zeros(b, m, h, dim, device=DEVICE, dtype=dtype)
            ll = torch.zeros(b, h, ((m + 31) // 32) * 32, device=DEVICE,
                             dtype=torch.float32)
            gg = torch.randn_like(oo)
            s0 = torch.zeros(1, dtype=torch.int64)
            with self.subTest(dim=dim, dtype=dtype):
                with self.assertRaisesRegex(RuntimeError, pattern):
                    _run_backward(gg, qq, kk, vv, None, oo, ll, s0, s0,
                                  max_q=m, max_k=n)

        # invalid mask / dropout / window combinations
        with self.assertRaisesRegex(RuntimeError, "Invalid value for `custom_mask_type`"):
            _run_backward(grad_out, q, k, v, None, out, lse, seed_t, offset_t,
                          max_q=m, max_k=n, mask_type=3)
        with self.assertRaisesRegex(RuntimeError, "Invalid value for `dropout_prob`"):
            _run_backward(grad_out, q, k, v, None, out, lse, seed_t, offset_t,
                          max_q=m, max_k=n, dropout_p=1.5)
        with self.assertRaisesRegex(
                RuntimeError, "bias_requires_grad is true but no bias"):
            _run_backward(grad_out, q, k, v, None, out, lse, seed_t, offset_t,
                          max_q=m, max_k=n, bias_requires_grad=True)
        with self.assertRaisesRegex(
                RuntimeError, "LocalAttention only supported in causal mode"):
            _run_backward(grad_out, q, k, v, None, out, lse, seed_t, offset_t,
                          max_q=m, max_k=n, mask_type=0, window_size=4)

        # varlen + bias not supported
        cu_q = torch.tensor([0, m], dtype=torch.int32, device=DEVICE)
        cu_k = torch.tensor([0, n], dtype=torch.int32, device=DEVICE)
        with self.assertRaisesRegex(RuntimeError, "cu seqlen \\+ bias"):
            _run_backward(grad_out, q, k, v, bias, out, lse, seed_t,
                          offset_t, cu_q, cu_k, m, n, 0)

        # shared_storage_dqdkdv requires same query/key seqlen
        with self.assertRaisesRegex(RuntimeError, "shared_storage_dqdkdv"):
            q2 = torch.randn(b, m, h, d, device=DEVICE, dtype=torch.float16)
            k2 = torch.randn(b, n + 5, h, d, device=DEVICE,
                             dtype=torch.float16)
            v2 = torch.randn(b, n + 5, h, d, device=DEVICE,
                             dtype=torch.float16)
            o2, l2, s2, of2, _, _ = _run_forward(q2, k2, v2)
            _run_backward(torch.randn_like(o2), q2, k2, v2, None, o2, l2,
                          s2, of2, max_q=m, max_k=n + 5,
                          shared_storage_dqdkdv=True)

    def test_autograd_dense(self):
        b, h, m, n = 1, 2, 65, 97
        for dtype, head_dim, mask_type in itertools.product(
                DTYPES, HEAD_DIMS, (0, 1, 2)):
            torch.manual_seed(29)
            scale = 1.0 / math.sqrt(head_dim)
            q = torch.randn(b, m, h, head_dim, device=DEVICE, dtype=dtype,
                            requires_grad=True)
            k = torch.randn(b, n, h, head_dim, device=DEVICE, dtype=dtype,
                            requires_grad=True)
            v = torch.randn(b, n, h, head_dim, device=DEVICE, dtype=dtype,
                            requires_grad=True)
            out, lse, seed_t, offset_t, _, _ = _run_forward(
                q, k, v, None, None, None, None, None, mask_type, scale)
            grad_out = torch.randn_like(out)
            dq, dk, dv = torch.autograd.grad(out, (q, k, v), grad_out)
            torch.cuda.synchronize()
            ref_dq, ref_dk, ref_dv = _ref_backward(
                q.detach(), k.detach(), v.detach(), grad_out, None, mask_type,
                scale)
            tag = f"autograd dtype={dtype} D={head_dim} mask={mask_type}"
            for name, got, ref in (("dq", dq, ref_dq), ("dk", dk, ref_dk),
                                   ("dv", dv, ref_dv)):
                err = (
                    got.transpose(1, 2).to(torch.float64) - ref
                ).abs().max().item()
                self.assertLessEqual(err, BWD_ATOL,
                                     f"{tag} {name}_err={err}")

    def test_autograd_varlen(self):
        lens_q = [17, 65, 33]
        lens_k = [31, 65, 127]
        h = 2
        b = len(lens_q)
        max_q, max_k = max(lens_q), max(lens_k)
        cu_q = torch.tensor([0] + list(itertools.accumulate(lens_q)),
                            dtype=torch.int32, device=DEVICE)
        cu_k = torch.tensor([0] + list(itertools.accumulate(lens_k)),
                            dtype=torch.int32, device=DEVICE)
        for dtype, head_dim, mask_type in itertools.product(
                DTYPES, HEAD_DIMS, (0, 1, 2)):
            torch.manual_seed(31)
            scale = 1.0 / math.sqrt(head_dim)
            q = torch.randn(1, sum(lens_q), h, head_dim, device=DEVICE,
                            dtype=dtype, requires_grad=True)
            k = torch.randn(1, sum(lens_k), h, head_dim, device=DEVICE,
                            dtype=dtype, requires_grad=True)
            v = torch.randn(1, sum(lens_k), h, head_dim, device=DEVICE,
                            dtype=dtype, requires_grad=True)
            out, lse, seed_t, offset_t, _, _ = _run_forward(
                q, k, v, None, cu_q, cu_k, max_q, max_k, mask_type, scale)
            grad_out = torch.randn_like(out)
            dq, dk, dv = torch.autograd.grad(out, (q, k, v), grad_out)
            torch.cuda.synchronize()
            tag = f"autograd varlen dtype={dtype} D={head_dim} mask={mask_type}"
            for bi in range(b):
                qs, qe = int(cu_q[bi]), int(cu_q[bi + 1])
                ks, ke = int(cu_k[bi]), int(cu_k[bi + 1])
                ref_dq, ref_dk, ref_dv = _ref_backward(
                    q.detach()[:, qs:qe], k.detach()[:, ks:ke],
                    v.detach()[:, ks:ke], grad_out[:, qs:qe], None,
                    mask_type, scale)
                for name, got, ref, s, e in (
                        ("dq", dq[:, qs:qe], ref_dq, qs, qe),
                        ("dk", dk[:, ks:ke], ref_dk, ks, ke),
                        ("dv", dv[:, ks:ke], ref_dv, ks, ke)):
                    err = (
                        got.transpose(1, 2).to(torch.float64) - ref
                    ).abs().max().item()
                    self.assertLessEqual(
                        err, BWD_ATOL,
                        f"{tag} batch={bi} {name}_err={err}")


class TestMemEffCutlass3Integration(unittest.TestCase):
    def _sdpa_dense_case(self, dtype, head_dim, b, h, m, n, causal,
                         bias_mode):
        torch.manual_seed(41)
        scale = 1.0 / math.sqrt(head_dim)
        q = torch.randn(b, h, m, head_dim, device=DEVICE, dtype=dtype,
                        requires_grad=True)
        k = torch.randn(b, h, n, head_dim, device=DEVICE, dtype=dtype,
                        requires_grad=True)
        v = torch.randn(b, h, n, head_dim, device=DEVICE, dtype=dtype,
                        requires_grad=True)
        bias = _make_bias(bias_mode, b, h, m, n, dtype)
        # Reference in float64 via MATH backend.
        qr = q.detach().double().requires_grad_(True)
        kr = k.detach().double().requires_grad_(True)
        vr = v.detach().double().requires_grad_(True)
        bias_r = None if bias is None else bias.detach().double()
        with torch.nn.attention.sdpa_kernel(
                [torch.nn.attention.SDPBackend.MATH]):
            out_ref = torch.nn.functional.scaled_dot_product_attention(
                qr, kr, vr, attn_mask=bias_r, is_causal=causal, scale=scale)
        # Actual via EFFICIENT_ATTENTION (dispatches to cutlass3 on 810E with
        # SDPA_BACKEND_MEM_EFFI_CE=1).
        with torch.nn.attention.sdpa_kernel(
                [torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION]):
            out = torch.nn.functional.scaled_dot_product_attention(
                q, k, v, attn_mask=bias, is_causal=causal, scale=scale)
        torch.cuda.synchronize()
        tag = (f"sdpa dtype={dtype} D={head_dim} shape={(b, h, m, n)} "
               f"causal={causal} bias={bias_mode}")
        out_err = (out.double() - out_ref).abs().max().item()
        self.assertLessEqual(out_err, FWD_ATOL, f"{tag} out_err={out_err}")

        grad_out = torch.randn_like(out)
        grad_out_r = grad_out.double()
        dq, dk, dv = torch.autograd.grad(out, (q, k, v), grad_out)
        dq_r, dk_r, dv_r = torch.autograd.grad(out_ref, (qr, kr, vr),
                                               grad_out_r)
        for name, got, ref in (("dq", dq, dq_r), ("dk", dk, dk_r),
                               ("dv", dv, dv_r)):
            err = (got.double() - ref).abs().max().item()
            self.assertLessEqual(err, BWD_ATOL, f"{tag} {name}_err={err}")

    def test_sdpa_dense_forward_backward(self):
        for dtype, head_dim, (causal, bias_mode) in itertools.product(
                DTYPES, HEAD_DIMS,
                ((False, "none"), (False, "full"), (True, "none"))):
            with self.subTest(dtype=dtype, D=head_dim, causal=causal,
                              bias=bias_mode):
                self._sdpa_dense_case(dtype, head_dim, 2, 2, 65, 97, causal,
                                      bias_mode)
        # Non-square with broadcast bias and no causal.
        for dtype, head_dim in itertools.product(DTYPES, HEAD_DIMS):
            with self.subTest(dtype=dtype, D=head_dim, bias="bcast_bh"):
                self._sdpa_dense_case(dtype, head_dim, 2, 2, 65, 65, False,
                                      "bcast_bh")

    def test_sdpa_training_step(self):
        # End-to-end linear + SDPA + linear training step vs MATH reference.
        for dtype in DTYPES:
            torch.manual_seed(43)
            b, h, m, d = 2, 2, 65, 64
            d_model = h * d
            w_qkv = torch.randn(d_model, 3 * d_model, device=DEVICE,
                                dtype=dtype) * 0.1
            w_qkv.requires_grad_(True)
            w_o = torch.randn(d_model, d_model, device=DEVICE,
                              dtype=dtype) * 0.1
            w_o.requires_grad_(True)
            x = torch.randn(b, m, d_model, device=DEVICE, dtype=dtype)
            with torch.nn.attention.sdpa_kernel(
                    [torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION]):
                qkv = x @ w_qkv
                qkv = qkv.view(b, m, 3, h, d)
                q, k, v = qkv.unbind(dim=2)
                q = q.transpose(1, 2)
                k = k.transpose(1, 2)
                v = v.transpose(1, 2)
                out = torch.nn.functional.scaled_dot_product_attention(
                    q, k, v, is_causal=True)
                y = out.transpose(1, 2).reshape(b, m, d_model) @ w_o
                loss = y.float().pow(2).mean()
                grads = torch.autograd.grad(loss, (w_qkv, w_o))
            self.assertTrue(all(torch.isfinite(g).all().item() for g in grads),
                            f"sdpa training step non-finite grads ({dtype})")

    def test_nested_tensor_sdpa_forward(self):
        lens = [17, 65, 33]
        h, d = 2, 64
        for dtype in DTYPES:
            torch.manual_seed(47)
            scale = 1.0 / math.sqrt(d)
            q_list = [torch.randn(li, h, d, device=DEVICE, dtype=dtype)
                      for li in lens]
            k_list = [torch.randn(li, h, d, device=DEVICE, dtype=dtype)
                      for li in lens]
            v_list = [torch.randn(li, h, d, device=DEVICE, dtype=dtype)
                      for li in lens]
            q_nt = torch.nested.nested_tensor(q_list).transpose(1, 2)
            k_nt = torch.nested.nested_tensor(k_list).transpose(1, 2)
            v_nt = torch.nested.nested_tensor(v_list).transpose(1, 2)
            with torch.nn.attention.sdpa_kernel(
                    [torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION]):
                out_nt = torch.nn.functional.scaled_dot_product_attention(
                    q_nt, k_nt, v_nt, is_causal=False, scale=scale)
            torch.cuda.synchronize()
            ref_lists = [torch.nn.functional.scaled_dot_product_attention(
                qi.transpose(0, 1).unsqueeze(0).double(),
                ki.transpose(0, 1).unsqueeze(0).double(),
                vi.transpose(0, 1).unsqueeze(0).double(),
                is_causal=False, scale=scale).squeeze(0)
                for qi, ki, vi in zip(q_list, k_list, v_list)]
            out_unbound = out_nt.unbind()
            for bi, (got, ref) in enumerate(zip(out_unbound, ref_lists)):
                err = (got.double() - ref).abs().max().item()
                self.assertLessEqual(
                    err, FWD_ATOL,
                    f"nested sdpa dtype={dtype} batch={bi} err={err}")


class TestMemEffCutlass3Dropout(unittest.TestCase):
    def test_dropout_seed_contract_and_edges(self):
        b, h, m, n, d = 1, 2, 17, 33, 64
        dtype = torch.float16
        scale = 1.0 / math.sqrt(d)
        torch.manual_seed(100)
        q = torch.randn(b, m, h, d, device=DEVICE, dtype=dtype)
        k = torch.randn(b, n, h, d, device=DEVICE, dtype=dtype)
        v = torch.randn(b, n, h, d, device=DEVICE, dtype=dtype)

        torch.manual_seed(101)
        o1, l1, s1, of1, _, _ = _run_forward(
            q, k, v, None, None, None, None, None, 0, scale, dropout_p=0.25)
        torch.manual_seed(101)
        o2, l2, s2, of2, _, _ = _run_forward(
            q, k, v, None, None, None, None, None, 0, scale, dropout_p=0.25)
        torch.manual_seed(102)
        o3, l3, s3, of3, _, _ = _run_forward(
            q, k, v, None, None, None, None, None, 0, scale, dropout_p=0.25)
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(o1, o2))
        self.assertTrue(torch.equal(l1, l2))
        self.assertEqual(int(s1.item()), int(s2.item()))
        self.assertEqual(int(of1.item()), int(of2.item()))
        self.assertNotEqual(int(s1.item()), int(s3.item()))
        self.assertFalse(torch.equal(o1, o3))

        # p=0 matches the no-dropout path bitwise.
        torch.manual_seed(103)
        o0, l0, _, _, _, _ = _run_forward(
            q, k, v, None, None, None, None, None, 0, scale)
        torch.manual_seed(104)
        o0d, l0d, _, _, _, _ = _run_forward(
            q, k, v, None, None, None, None, None, 0, scale, dropout_p=0.0)
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(o0, o0d))
        self.assertTrue(torch.equal(l0, l0d))

        # p=1: output is zero, LSE is unchanged, and all grads vanish.
        torch.manual_seed(105)
        op1, lp1, sp1, ofp1, _, _ = _run_forward(
            q, k, v, None, None, None, None, None, 0, scale, dropout_p=1.0)
        torch.cuda.synchronize()
        self.assertTrue(bool((op1 == 0).all().item()))
        self.assertTrue(torch.equal(lp1, l0))
        grad_out = torch.randn_like(op1)
        bias = torch.randn(b, h, m, n, device=DEVICE, dtype=dtype)
        dq, dk, dv, db = _run_backward(
            grad_out, q, k, v, bias, op1, lp1, sp1, ofp1,
            None, None, m, n, 0, scale, dropout_p=1.0,
            bias_requires_grad=True)
        torch.cuda.synchronize()
        for g in (dq, dk, dv, db):
            self.assertTrue(bool((g == 0).all().item()))

    def test_dropout_forward_backward_reference(self):
        b, h, m, n, d = 1, 2, 17, 33, 64
        for dtype, mask_type, bias_mode, p in itertools.product(
                (torch.float16, torch.bfloat16, torch.float32), (0, 1),
                ("none", "full"), (0.25, 0.5)):
            torch.manual_seed(211)
            scale = 1.0 / math.sqrt(d)
            q = torch.randn(b, m, h, d, device=DEVICE, dtype=dtype)
            k = torch.randn(b, n, h, d, device=DEVICE, dtype=dtype)
            v = torch.randn(b, n, h, d, device=DEVICE, dtype=dtype)
            bias = _make_bias(bias_mode, b, h, m, n, dtype)
            torch.manual_seed(313)
            out, lse, seed_t, offset_t, _, _ = _run_forward(
                q, k, v, bias, None, None, None, None, mask_type, scale,
                dropout_p=p)
            torch.cuda.synchronize()
            seed = int(seed_t.item())
            offset = int(offset_t.item())
            z = _dropout_z(seed, offset, b, h, m, n, p, DEVICE)
            tag = f"dtype={dtype} mask={mask_type} bias={bias_mode} p={p}"
            ftol = F32_FWD_ATOL if dtype == torch.float32 else FWD_ATOL
            ltol = F32_LSE_ATOL if dtype == torch.float32 else LSE_ATOL
            btol = F32_BWD_ATOL if dtype == torch.float32 else BWD_ATOL
            ref_out, ref_lse = _ref_forward(q, k, v, bias, mask_type, scale,
                                            z=z)
            out_err = (
                out.transpose(1, 2).double() - ref_out
            ).abs().max().item()
            self.assertLessEqual(out_err, ftol, f"{tag} out_err={out_err}")
            lse_err = (
                lse[:, :, :m].double() - ref_lse
            ).abs().max().item()
            self.assertLessEqual(lse_err, ltol, f"{tag} lse_err={lse_err}")

            grad_out = torch.randn_like(out)
            dq, dk, dv, db = _run_backward(
                grad_out, q, k, v, bias, out, lse, seed_t, offset_t,
                None, None, m, n, mask_type, scale, dropout_p=p,
                bias_requires_grad=bias is not None)
            torch.cuda.synchronize()
            ref_dq, ref_dk, ref_dv = _ref_backward(
                q, k, v, grad_out, bias, mask_type, scale, z=z)
            for name, got, ref in (("dq", dq, ref_dq), ("dk", dk, ref_dk),
                                   ("dv", dv, ref_dv)):
                err = (
                    got.transpose(1, 2).double() - ref
                ).abs().max().item()
                self.assertLessEqual(err, btol, f"{tag} {name}_err={err}")
            if bias is not None:
                ref_db = _ref_grad_bias(q, k, v, grad_out, bias, mask_type,
                                        scale, z=z)
                db_err = (db.double() - ref_db).abs().max().item()
                self.assertLessEqual(db_err, btol, f"{tag} db_err={db_err}")
            else:
                self.assertTrue(db is None or not db.defined(), tag)

    def test_dropout_varlen_reference(self):
        lens_q = [9, 17, 5]
        lens_k = [13, 19, 7]
        h, d = 2, 64
        b = len(lens_q)
        max_q, max_k = max(lens_q), max(lens_k)
        cu_q = torch.tensor([0] + list(itertools.accumulate(lens_q)),
                            dtype=torch.int32, device=DEVICE)
        cu_k = torch.tensor([0] + list(itertools.accumulate(lens_k)),
                            dtype=torch.int32, device=DEVICE)
        p = 0.25
        for dtype, mask_type in itertools.product(DTYPES, (0, 1)):
            torch.manual_seed(401)
            scale = 1.0 / math.sqrt(d)
            q = torch.randn(1, sum(lens_q), h, d, device=DEVICE, dtype=dtype)
            k = torch.randn(1, sum(lens_k), h, d, device=DEVICE, dtype=dtype)
            v = torch.randn(1, sum(lens_k), h, d, device=DEVICE, dtype=dtype)
            torch.manual_seed(503)
            out, lse, seed_t, offset_t, _, _ = _run_forward(
                q, k, v, None, cu_q, cu_k, max_q, max_k, mask_type, scale,
                dropout_p=p)
            torch.cuda.synchronize()
            seed = int(seed_t.item())
            offset = int(offset_t.item())
            grad_out = torch.randn_like(out)
            dq, dk, dv, _ = _run_backward(
                grad_out, q, k, v, None, out, lse, seed_t, offset_t,
                cu_q, cu_k, max_q, max_k, mask_type, scale, dropout_p=p)
            torch.cuda.synchronize()
            tag = f"varlen dropout dtype={dtype} mask={mask_type}"
            for bi in range(b):
                qs, qe = int(cu_q[bi]), int(cu_q[bi + 1])
                ks, ke = int(cu_k[bi]), int(cu_k[bi + 1])
                m_i, n_i = qe - qs, ke - ks
                z_i = _dropout_z(seed, offset + bi * h * max_q * max_k,
                                 1, h, m_i, n_i, p, DEVICE,
                                 stride_m=max_q, stride_n=max_k)
                qb, kb, vb = q[:, qs:qe], k[:, ks:ke], v[:, ks:ke]
                gob = grad_out[:, qs:qe]
                ref_out, ref_lse = _ref_forward(qb, kb, vb, None, mask_type,
                                                scale, z=z_i)
                out_err = (
                    out[:, qs:qe].transpose(1, 2).double() - ref_out
                ).abs().max().item()
                self.assertLessEqual(
                    out_err, FWD_ATOL, f"{tag} b={bi} out_err={out_err}")
                lse_err = (
                    lse[bi, :, :m_i].double() - ref_lse
                ).abs().max().item()
                self.assertLessEqual(
                    lse_err, LSE_ATOL, f"{tag} b={bi} lse_err={lse_err}")
                ref_dq, ref_dk, ref_dv = _ref_backward(
                    qb, kb, vb, gob, None, mask_type, scale, z=z_i)
                for name, got, ref in (
                        ("dq", dq[:, qs:qe], ref_dq),
                        ("dk", dk[:, ks:ke], ref_dk),
                        ("dv", dv[:, ks:ke], ref_dv)):
                    err = (
                        got.transpose(1, 2).double() - ref
                    ).abs().max().item()
                    self.assertLessEqual(
                        err, BWD_ATOL, f"{tag} b={bi} {name}_err={err}")

    def test_dropout_sdpa_autograd(self):
        b, h, m, d = 1, 2, 33, 64
        for dtype in DTYPES:
            torch.manual_seed(601)
            scale = 1.0 / math.sqrt(d)
            q = torch.randn(b, h, m, d, device=DEVICE, dtype=dtype,
                            requires_grad=True)
            k = torch.randn(b, h, m, d, device=DEVICE, dtype=dtype,
                            requires_grad=True)
            v = torch.randn(b, h, m, d, device=DEVICE, dtype=dtype,
                            requires_grad=True)

            def run(seed):
                torch.manual_seed(seed)
                with torch.nn.attention.sdpa_kernel(
                        [torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION]):
                    out = torch.nn.functional.scaled_dot_product_attention(
                        q, k, v, dropout_p=0.3, is_causal=True, scale=scale)
                    grads = torch.autograd.grad(out.sum(), (q, k, v))
                torch.cuda.synchronize()
                return out, grads

            out1, grads1 = run(701)
            out2, grads2 = run(701)
            out3, _ = run(702)
            self.assertTrue(torch.equal(out1, out2), f"dtype={dtype}")
            for g1, g2 in zip(grads1, grads2):
                self.assertTrue(torch.equal(g1, g2), f"dtype={dtype}")
            for g in grads1:
                self.assertTrue(bool(torch.isfinite(g).all().item()),
                                f"dtype={dtype}")
            self.assertFalse(torch.equal(out1, out3), f"dtype={dtype}")


class TestMemEffCutlass3Features(unittest.TestCase):
    def _ref_check(self, dtype, head_dim, b, h, m, n, mask_type, bias=None,
                   window=None, p=0.0, bias_grad=False, tag=""):
        torch.manual_seed(811)
        scale = 1.0 / math.sqrt(head_dim)
        q = torch.randn(b, m, h, head_dim, device=DEVICE, dtype=dtype)
        k = torch.randn(b, n, h, head_dim, device=DEVICE, dtype=dtype)
        v = torch.randn(b, n, h, head_dim, device=DEVICE, dtype=dtype)
        out, lse, seed_t, offset_t, _, _ = _run_forward(
            q, k, v, bias, None, None, None, None, mask_type, scale,
            dropout_p=p, window_size=window)
        grad_out = torch.randn_like(out)
        dq, dk, dv, db = _run_backward(
            grad_out, q, k, v, bias, out, lse, seed_t, offset_t,
            None, None, m, n, mask_type, scale, dropout_p=p,
            bias_requires_grad=bias_grad, window_size=window)
        torch.cuda.synchronize()
        ftol = F32_FWD_ATOL if dtype == torch.float32 else FWD_ATOL
        ltol = F32_LSE_ATOL if dtype == torch.float32 else LSE_ATOL
        btol = F32_BWD_ATOL if dtype == torch.float32 else BWD_ATOL
        z = None
        if p > 0.0:
            z = _dropout_z(int(seed_t.item()), int(offset_t.item()),
                           b, h, m, n, p, DEVICE)
        ref_out, ref_lse = _ref_forward(q, k, v, bias, mask_type, scale,
                                        window=window, z=z)
        out_err = (
            out.transpose(1, 2).double() - ref_out
        ).abs().max().item()
        lse_err = (
            lse[:, :, :m].double() - ref_lse
        ).abs().max().item()
        self.assertLessEqual(out_err, ftol, f"{tag} out_err={out_err}")
        self.assertLessEqual(lse_err, ltol, f"{tag} lse_err={lse_err}")
        ref_dq, ref_dk, ref_dv = _ref_backward(
            q, k, v, grad_out, bias, mask_type, scale, window=window, z=z)
        for name, got, ref in (("dq", dq, ref_dq), ("dk", dk, ref_dk),
                               ("dv", dv, ref_dv)):
            err = (
                got.transpose(1, 2).double() - ref
            ).abs().max().item()
            self.assertLessEqual(err, btol, f"{tag} {name}_err={err}")
        if bias_grad:
            ref_db = _ref_grad_bias(q, k, v, grad_out, bias, mask_type,
                                    scale, window=window, z=z)
            db_err = (db.double() - ref_db).abs().max().item()
            self.assertLessEqual(db_err, btol, f"{tag} db_err={db_err}")
            self.assertEqual(db.stride(-1), 1, tag)
        return out, lse, dq, dk, dv, db

    def test_window_size(self):
        shapes = [(1, 2, 33, 33), (1, 2, 33, 65), (2, 1, 65, 33)]
        for dtype, shape, mask_type, window in itertools.product(
                DTYPES, shapes, (1, 2), (1, 4, 16, 1000)):
            b, h, m, n = shape
            tag = (f"window dtype={dtype} shape={shape} mask={mask_type} "
                   f"window={window}")
            self._ref_check(dtype, 64, b, h, m, n, mask_type,
                            window=window, tag=tag)

        # window combined with bias (and grad_bias)
        b, h, m, n = 1, 2, 33, 65
        for dtype, mask_type, mode in itertools.product(
                DTYPES, (1, 2), ("full", "bcast_h")):
            torch.manual_seed(821)
            bias = _make_bias(mode, b, h, m, n, dtype)
            tag = f"window bias dtype={dtype} mask={mask_type} mode={mode}"
            self._ref_check(dtype, 64, b, h, m, n, mask_type, bias=bias,
                            window=8, bias_grad=True, tag=tag)

    def test_window_size_zero_matches_none(self):
        b, h, m, n, d = 1, 2, 33, 65, 64
        for dtype in DTYPES:
            torch.manual_seed(831)
            scale = 1.0 / math.sqrt(d)
            q = torch.randn(b, m, h, d, device=DEVICE, dtype=dtype)
            k = torch.randn(b, n, h, d, device=DEVICE, dtype=dtype)
            v = torch.randn(b, n, h, d, device=DEVICE, dtype=dtype)
            o0, l0, s0, of0, _, _ = _run_forward(
                q, k, v, None, None, None, None, None, 1, scale)
            o1, l1, s1, of1, _, _ = _run_forward(
                q, k, v, None, None, None, None, None, 1, scale,
                window_size=0)
            torch.cuda.synchronize()
            self.assertTrue(torch.equal(o0, o1), f"{dtype}")
            self.assertTrue(torch.equal(l0, l1), f"{dtype}")
            grad_out = torch.randn_like(o0)
            a = _run_backward(grad_out, q, k, v, None, o0, l0, s0, of0,
                              None, None, m, n, 1, scale)
            b_ = _run_backward(grad_out, q, k, v, None, o0, l0, s0, of0,
                               None, None, m, n, 1, scale, window_size=0)
            torch.cuda.synchronize()
            for x, y in zip(a[:3], b_[:3]):
                self.assertTrue(torch.equal(x, y), f"{dtype}")

    def test_varlen_seqlen_k(self):
        lens_q = [17, 33, 9]
        lens_k = [31, 65, 15]
        seq_lens_k = [20, 0, 15]
        h, d = 2, 64
        b = len(lens_q)
        max_q, max_k = max(lens_q), max(lens_k)
        cu_q = torch.tensor([0] + list(itertools.accumulate(lens_q)),
                            dtype=torch.int32, device=DEVICE)
        cu_k = torch.tensor([0] + list(itertools.accumulate(lens_k)),
                            dtype=torch.int32, device=DEVICE)
        sk = torch.tensor(seq_lens_k, dtype=torch.int32, device=DEVICE)
        for dtype, mask_type in itertools.product(DTYPES, (0, 1, 2)):
            torch.manual_seed(841)
            scale = 1.0 / math.sqrt(d)
            q = torch.randn(1, sum(lens_q), h, d, device=DEVICE, dtype=dtype)
            k = torch.randn(1, sum(lens_k), h, d, device=DEVICE, dtype=dtype)
            v = torch.randn(1, sum(lens_k), h, d, device=DEVICE, dtype=dtype)
            out, lse, seed_t, offset_t, mq, mk = _run_forward(
                q, k, v, None, cu_q, cu_k, max_q, max_k, mask_type, scale,
                seqlen_k=sk)
            torch.cuda.synchronize()
            tag = f"seqlen_k dtype={dtype} mask={mask_type}"
            self.assertEqual(int(mq), max_q, tag)
            self.assertEqual(int(mk), max_k, tag)
            grad_out = torch.randn_like(out)
            dq, dk, dv, _ = _run_backward(
                grad_out, q, k, v, None, out, lse, seed_t, offset_t,
                cu_q, cu_k, max_q, max_k, mask_type, scale, seqlen_k=sk)
            torch.cuda.synchronize()
            # Autograd path: exercises the derivatives.yaml seqlen_k forwarding.
            qa = q.detach().clone().requires_grad_(True)
            ka = k.detach().clone().requires_grad_(True)
            va = v.detach().clone().requires_grad_(True)
            autograd_out, _, _, _, _, _ = _run_forward(
                qa, ka, va, None, cu_q, cu_k, max_q, max_k, mask_type, scale,
                seqlen_k=sk)
            ga_q, ga_k, ga_v = torch.autograd.grad(
                autograd_out, (qa, ka, va), grad_out)
            torch.cuda.synchronize()
            for name, a, b_ in (("dq", dq, ga_q), ("dk", dk, ga_k),
                                ("dv", dv, ga_v)):
                self.assertTrue(torch.equal(a, b_),
                                f"{tag} autograd {name} differs from direct")
            for bi in range(b):
                qs, qe = int(cu_q[bi]), int(cu_q[bi + 1])
                ks, ke = int(cu_k[bi]), int(cu_k[bi + 1])
                n_i = seq_lens_k[bi]
                qb = q[:, qs:qe]
                kb = k[:, ks:ks + n_i]
                vb = v[:, ks:ks + n_i]
                ref_out, ref_lse = _ref_forward(qb, kb, vb, None, mask_type,
                                                scale)
                got_out = out[:, qs:qe].transpose(1, 2).double()
                out_err = (got_out - ref_out).abs().max().item()
                self.assertLessEqual(
                    out_err, FWD_ATOL, f"{tag} b={bi} out_err={out_err}")
                rows = qe - qs
                lse_err = (
                    lse[bi, :, :rows].double() - ref_lse
                ).abs().max().item()
                self.assertLessEqual(
                    lse_err, LSE_ATOL, f"{tag} b={bi} lse_err={lse_err}")
                # Backward: valid prefix matches the reference, and rows
                # beyond the effective seqlen_k have zero gradients.
                gob = grad_out[:, qs:qe]
                ref_dq, ref_dk, ref_dv = _ref_backward(
                    qb, kb, vb, gob, None, mask_type, scale)
                dq_err = (
                    dq[:, qs:qe].transpose(1, 2).double() - ref_dq
                ).abs().max().item()
                self.assertLessEqual(
                    dq_err, BWD_ATOL, f"{tag} b={bi} dq_err={dq_err}")
                if n_i > 0:
                    dk_err = (
                        dk[:, ks:ks + n_i].transpose(1, 2).double() - ref_dk
                    ).abs().max().item()
                    self.assertLessEqual(
                        dk_err, BWD_ATOL, f"{tag} b={bi} dk_err={dk_err}")
                    dv_err = (
                        dv[:, ks:ks + n_i].transpose(1, 2).double() - ref_dv
                    ).abs().max().item()
                    self.assertLessEqual(
                        dv_err, BWD_ATOL, f"{tag} b={bi} dv_err={dv_err}")
                if ke > ks + n_i:
                    self.assertTrue(
                        bool((dk[:, ks + n_i:ke] == 0).all().item()),
                        f"{tag} b={bi} dk tail not zero")
                    self.assertTrue(
                        bool((dv[:, ks + n_i:ke] == 0).all().item()),
                        f"{tag} b={bi} dv tail not zero")

    def test_varlen_seqlen_k_validation(self):
        # seqlen_k must be a 1-D int32 tensor with one entry per batch.
        h, d = 2, 64
        dtype = torch.float16
        torch.manual_seed(842)
        scale = 1.0 / math.sqrt(d)
        lens_q = [9, 17, 5]
        lens_k = [13, 19, 7]
        max_q, max_k = max(lens_q), max(lens_k)
        cu_q = torch.tensor([0] + list(itertools.accumulate(lens_q)),
                            dtype=torch.int32, device=DEVICE)
        cu_k = torch.tensor([0] + list(itertools.accumulate(lens_k)),
                            dtype=torch.int32, device=DEVICE)
        q = torch.randn(1, sum(lens_q), h, d, device=DEVICE, dtype=dtype)
        k = torch.randn(1, sum(lens_k), h, d, device=DEVICE, dtype=dtype)
        v = torch.randn(1, sum(lens_k), h, d, device=DEVICE, dtype=dtype)
        out, lse, seed_t, offset_t, _, _ = _run_forward(
            q, k, v, None, cu_q, cu_k, max_q, max_k, 0, scale)
        torch.cuda.synchronize()
        grad_out = torch.randn_like(out)
        bad_2d = torch.ones((3, 1), dtype=torch.int32, device=DEVICE)
        bad_len = torch.ones(2, dtype=torch.int32, device=DEVICE)
        for sk in (bad_2d, bad_len):
            with self.assertRaisesRegex(RuntimeError, "seqlen_k"):
                _run_forward(q, k, v, None, cu_q, cu_k, max_q, max_k, 0,
                             scale, seqlen_k=sk)
            with self.assertRaisesRegex(RuntimeError, "seqlen_k"):
                _run_backward(
                    grad_out, q, k, v, None, out, lse, seed_t, offset_t,
                    cu_q, cu_k, max_q, max_k, 0, scale, seqlen_k=sk)

        # Dense inputs reject seqlen_k: per-batch lengths only apply to varlen.
        qd = torch.randn(1, 9, h, d, device=DEVICE, dtype=dtype)
        kd = torch.randn(1, 13, h, d, device=DEVICE, dtype=dtype)
        vd = torch.randn(1, 13, h, d, device=DEVICE, dtype=dtype)
        with self.assertRaisesRegex(RuntimeError, "seqlen_k"):
            _run_forward(qd, kd, vd, seqlen_k=bad_2d)
        sk_dense = torch.tensor([1], dtype=torch.int32, device=DEVICE)
        with self.assertRaisesRegex(RuntimeError, "varlen"):
            _run_forward(qd, kd, vd, seqlen_k=sk_dense)
        out_d, lse_d, seed_d, offset_d, _, _ = _run_forward(qd, kd, vd)
        torch.cuda.synchronize()
        grad_out_d = torch.randn_like(out_d)
        with self.assertRaisesRegex(RuntimeError, "varlen"):
            _run_backward(grad_out_d, qd, kd, vd, None, out_d, lse_d,
                          seed_d, offset_d, max_q=9, max_k=13,
                          seqlen_k=sk_dense)

    def test_varlen_seqlen_k_out_of_range_clamped(self):
        # Out-of-range per-batch lengths are clamped to the batch's K/V span:
        # negative -> 0, greater than span -> span.
        h, d = 2, 64
        lens_q = [9, 17, 5]
        lens_k = [13, 19, 7]
        max_q, max_k = max(lens_q), max(lens_k)
        cu_q = torch.tensor([0] + list(itertools.accumulate(lens_q)),
                            dtype=torch.int32, device=DEVICE)
        cu_k = torch.tensor([0] + list(itertools.accumulate(lens_k)),
                            dtype=torch.int32, device=DEVICE)
        sk_oob = torch.tensor([100, -5, 7], dtype=torch.int32, device=DEVICE)
        sk_ok = torch.tensor([13, 0, 7], dtype=torch.int32, device=DEVICE)
        for dtype, mask_type in itertools.product(
                (*DTYPES, torch.float32), (0, 1, 2)):
            torch.manual_seed(844)
            scale = 1.0 / math.sqrt(d)
            q = torch.randn(1, sum(lens_q), h, d, device=DEVICE, dtype=dtype)
            k = torch.randn(1, sum(lens_k), h, d, device=DEVICE, dtype=dtype)
            v = torch.randn(1, sum(lens_k), h, d, device=DEVICE, dtype=dtype)
            out_oob, lse_oob, seed_oob, off_oob, _, _ = _run_forward(
                q, k, v, None, cu_q, cu_k, max_q, max_k, mask_type, scale,
                seqlen_k=sk_oob)
            out_ok, lse_ok, seed_ok, off_ok, _, _ = _run_forward(
                q, k, v, None, cu_q, cu_k, max_q, max_k, mask_type, scale,
                seqlen_k=sk_ok)
            torch.cuda.synchronize()
            tag = f"seqlen_k clamp dtype={dtype} mask={mask_type}"
            self.assertTrue(torch.equal(out_oob, out_ok), f"{tag} out differs")
            self.assertTrue(torch.equal(lse_oob, lse_ok), f"{tag} lse differs")
            grad_out = torch.randn_like(out_ok)
            bwd_oob = _run_backward(
                grad_out, q, k, v, None, out_oob, lse_oob, seed_oob, off_oob,
                cu_q, cu_k, max_q, max_k, mask_type, scale, seqlen_k=sk_oob)
            bwd_ok = _run_backward(
                grad_out, q, k, v, None, out_ok, lse_ok, seed_ok, off_ok,
                cu_q, cu_k, max_q, max_k, mask_type, scale, seqlen_k=sk_ok)
            torch.cuda.synchronize()
            for name, a, b_ in zip(("dq", "dk", "dv"), bwd_oob[:3],
                                   bwd_ok[:3]):
                self.assertTrue(torch.equal(a, b_),
                                f"{tag} {name} differs")

    def test_varlen_max_seqlen_validation(self):
        # max_seqlen_q/max_seqlen_k size the launch grid and the LSE buffer
        # while the kernels derive each segment from cu_seqlens; inconsistent
        # values must be rejected instead of silently dropping output rows.
        h, d = 2, 64
        dtype = torch.float16
        torch.manual_seed(846)
        scale = 1.0 / math.sqrt(d)
        lens_q = [9, 17, 5]
        lens_k = [13, 19, 7]
        max_q, max_k = max(lens_q), max(lens_k)
        cu_q = torch.tensor([0] + list(itertools.accumulate(lens_q)),
                            dtype=torch.int32, device=DEVICE)
        cu_k = torch.tensor([0] + list(itertools.accumulate(lens_k)),
                            dtype=torch.int32, device=DEVICE)
        q = torch.randn(1, sum(lens_q), h, d, device=DEVICE, dtype=dtype)
        k = torch.randn(1, sum(lens_k), h, d, device=DEVICE, dtype=dtype)
        v = torch.randn(1, sum(lens_k), h, d, device=DEVICE, dtype=dtype)

        # max_seqlen_q must be positive and must not exceed the total number
        # of query tokens; these checks only need tensor shapes and always
        # run. Covering every segment needs the offsets on the host, so that
        # check only runs with the validation variable set.
        for mq in (0, -1, sum(lens_q) + 1):
            with self.subTest(max_q=mq):
                with self.assertRaisesRegex(RuntimeError, "max_seqlen_q"):
                    _run_forward(q, k, v, None, cu_q, cu_k, mq, max_k, 0,
                                 scale)
        # Same contract for max_seqlen_k against the K/V buffer.
        for mk in (0, -1, sum(lens_k) + 1):
            with self.subTest(max_k=mk):
                with self.assertRaisesRegex(RuntimeError, "max_seqlen_k"):
                    _run_forward(q, k, v, None, cu_q, cu_k, max_q, mk, 0,
                                 scale)
        # Without the validation variable a maximum below the largest segment
        # is accepted, like the legacy backend.
        with _env_override(VALIDATE_VARLEN_ENV, None):
            _run_forward(q, k, v, None, cu_q, cu_k, max_q - 1, max_k, 0,
                         scale)

        cu_q_short = torch.tensor([0, 9, 21, 26], dtype=torch.int32,
                                  device=DEVICE)
        cu_k_long = torch.tensor([0, 13, 32, 40], dtype=torch.int32,
                                 device=DEVICE)
        cu_q_unsorted = torch.tensor([0, 9, 5, 31], dtype=torch.int32,
                                     device=DEVICE)
        out, lse, seed_t, offset_t, _, _ = _run_forward(
            q, k, v, None, cu_q, cu_k, max_q, max_k, 0, scale)
        grad_out = torch.randn_like(out)
        # The backward pass always rejects a non-positive maximum.
        for mq, mk, pattern in (
                (0, max_k, "max_seqlen_q"),
                (max_q, 0, "max_seqlen_k")):
            with self.subTest(bwd=(mq, mk)):
                with self.assertRaisesRegex(RuntimeError, pattern):
                    _run_backward(
                        grad_out, q, k, v, None, out, lse, seed_t, offset_t,
                        cu_q, cu_k, mq, mk, 0, scale)
        with _env_override(VALIDATE_VARLEN_ENV, "1"):
            for mq, mk, pattern in (
                    (max_q - 1, max_k, "max_seqlen_q"),
                    (max_q, max_k - 1, "max_seqlen_k")):
                with self.subTest(fwd=(mq, mk)):
                    with self.assertRaisesRegex(RuntimeError, pattern):
                        _run_forward(q, k, v, None, cu_q, cu_k, mq, mk, 0,
                                     scale)
            # The offsets must describe exactly the Q/K buffers.
            for cu_q_bad, cu_k_bad, pattern in (
                    (cu_q_short, cu_k, "cu_seqlens_q must end"),
                    (cu_q, cu_k_long, "cu_seqlens_k must end"),
                    (cu_q_unsorted, cu_k, "non-decreasing")):
                with self.subTest(fwd_offsets=pattern):
                    with self.assertRaisesRegex(RuntimeError, pattern):
                        _run_forward(q, k, v, None, cu_q_bad, cu_k_bad,
                                     max_q, max_k, 0, scale)
            # seqlen_k narrows the effective K length, so a max_seqlen_k that
            # covers the clamped lengths stays valid even below the K span.
            sk = torch.tensor([2, 1, 1], dtype=torch.int32, device=DEVICE)
            _run_forward(q, k, v, None, cu_q, cu_k, max_q, 3, 0, scale,
                         seqlen_k=sk)
            # The same checks run on the backward pass.
            for mq, mk, pattern in (
                    (max_q - 1, max_k, "max_seqlen_q"),
                    (max_q, max_k - 1, "max_seqlen_k")):
                with self.subTest(bwd=(mq, mk)):
                    with self.assertRaisesRegex(RuntimeError, pattern):
                        _run_backward(
                            grad_out, q, k, v, None, out, lse, seed_t, offset_t,
                            cu_q, cu_k, mq, mk, 0, scale)
            with self.assertRaisesRegex(RuntimeError, "cu_seqlens_q must end"):
                _run_backward(
                    grad_out, q, k, v, None, out, lse, seed_t, offset_t,
                    cu_q_short, cu_k, max_q, max_k, 0, scale)

    def test_invalid_bias_validation(self):
        b, h, m, n, d = 1, 2, 17, 33, 64
        dtype = torch.float16
        torch.manual_seed(843)
        scale = 1.0 / math.sqrt(d)
        q = torch.randn(b, m, h, d, device=DEVICE, dtype=dtype)
        k = torch.randn(b, n, h, d, device=DEVICE, dtype=dtype)
        v = torch.randn(b, n, h, d, device=DEVICE, dtype=dtype)
        out, lse, seed_t, offset_t, _, _ = _run_forward(
            q, k, v, None, None, None, None, None, 0, scale)
        torch.cuda.synchronize()
        grad_out = torch.randn_like(out)
        bad_biases = (
            torch.ones((), device=DEVICE, dtype=dtype),
            torch.ones((b, h, m), device=DEVICE, dtype=dtype),
        )
        for bad in bad_biases:
            for bias_requires_grad in (False, True):
                with self.assertRaisesRegex(
                        RuntimeError, "Bias expected in BMHK format"):
                    _run_backward(
                        grad_out, q, k, v, bad, out, lse, seed_t, offset_t,
                        None, None, m, n, 0, scale,
                        bias_requires_grad=bias_requires_grad)
            with self.assertRaisesRegex(
                    RuntimeError, "Bias expected in BMHK format"):
                _run_forward(q, k, v, bad, None, None, None, None, 0, scale)

    def test_empty_and_zero_seqlen(self):
        for dtype in DTYPES:
            torch.manual_seed(851)
            h, d = 2, 64
            # batch = 0
            q = torch.empty(0, 17, h, d, device=DEVICE, dtype=dtype)
            k = torch.empty(0, 19, h, d, device=DEVICE, dtype=dtype)
            v = torch.empty(0, 19, h, d, device=DEVICE, dtype=dtype)
            out, lse, seed_t, offset_t, mq, mk = _run_forward(q, k, v)
            torch.cuda.synchronize()
            self.assertEqual(tuple(out.shape), (0, 17, h, d))
            self.assertEqual(int(mq), 17)
            self.assertEqual(int(mk), 19)
            grad_out = torch.randn_like(out)
            dq, dk, dv, _ = _run_backward(
                grad_out, q, k, v, None, out, lse, seed_t, offset_t,
                max_q=17, max_k=19)
            torch.cuda.synchronize()
            self.assertEqual(tuple(dq.shape), (0, 17, h, d))
            self.assertEqual(tuple(dk.shape), (0, 19, h, d))

            # M = 0
            b, n = 1, 19
            q = torch.empty(b, 0, h, d, device=DEVICE, dtype=dtype)
            k = torch.randn(b, n, h, d, device=DEVICE, dtype=dtype)
            v = torch.randn(b, n, h, d, device=DEVICE, dtype=dtype)
            out, lse, seed_t, offset_t, mq, mk = _run_forward(q, k, v)
            torch.cuda.synchronize()
            self.assertEqual(tuple(out.shape), (b, 0, h, d))
            self.assertEqual(tuple(lse.shape), (b, h, 0))
            grad_out = torch.empty_like(out)
            dq, dk, dv, _ = _run_backward(
                grad_out, q, k, v, None, out, lse, seed_t, offset_t,
                max_q=0, max_k=n)
            torch.cuda.synchronize()
            self.assertEqual(tuple(dq.shape), (b, 0, h, d))
            self.assertTrue(bool((dk == 0).all().item()))

            # N = 0: O is zero and LSE is 0 for real rows / +inf for padding.
            b, m = 1, 17
            q = torch.randn(b, m, h, d, device=DEVICE, dtype=dtype)
            k = torch.empty(b, 0, h, d, device=DEVICE, dtype=dtype)
            v = torch.empty(b, 0, h, d, device=DEVICE, dtype=dtype)
            out, lse, seed_t, offset_t, mq, mk = _run_forward(q, k, v)
            torch.cuda.synchronize()
            self.assertEqual(tuple(out.shape), (b, m, h, d))
            self.assertTrue(bool((out == 0).all().item()))
            self.assertTrue(bool((lse[:, :, :m] == 0).all().item()))
            if lse.size(2) > m:
                self.assertTrue(
                    bool(torch.isposinf(lse[:, :, m:]).all().item()))

    def test_head_dim_8_and_extended(self):
        b, h, m, n = 1, 2, 17, 33
        for dtype, mask_type in itertools.product(
                (torch.float16, torch.bfloat16, torch.float32), (0, 1)):
            tag = f"headdim8 dtype={dtype} mask={mask_type}"
            self._ref_check(dtype, 8, b, h, m, n, mask_type, tag=tag)
        for dtype, head_dim, mask_type in itertools.product(
                DTYPES, EXT_HEAD_DIMS, (0, 1)):
            tag = f"ext dtype={dtype} D={head_dim} mask={mask_type}"
            self._ref_check(dtype, head_dim, b, h, m, n, mask_type, tag=tag)

    def test_f32_forward_backward(self):
        for head_dim, mask_type in itertools.product(
                F32_HEAD_DIMS, (0, 1, 2)):
            tag = f"f32 D={head_dim} mask={mask_type}"
            self._ref_check(torch.float32, head_dim, 1, 2, 17, 33, mask_type,
                            tag=tag)
        for head_dim in (32, 64, 128):
            torch.manual_seed(853)
            bias = _make_bias("full", 1, 2, 33, 65, torch.float32)
            tag = f"f32 bias D={head_dim}"
            self._ref_check(torch.float32, head_dim, 1, 2, 33, 65, 1,
                            bias=bias, bias_grad=True, tag=tag)

        # f32 varlen forward+backward
        lens_q = [9, 17]
        lens_k = [13, 19]
        h, d = 2, 64
        max_q, max_k = max(lens_q), max(lens_k)
        cu_q = torch.tensor([0] + list(itertools.accumulate(lens_q)),
                            dtype=torch.int32, device=DEVICE)
        cu_k = torch.tensor([0] + list(itertools.accumulate(lens_k)),
                            dtype=torch.int32, device=DEVICE)
        torch.manual_seed(861)
        scale = 1.0 / math.sqrt(d)
        q = torch.randn(1, sum(lens_q), h, d, device=DEVICE,
                        dtype=torch.float32)
        k = torch.randn(1, sum(lens_k), h, d, device=DEVICE,
                        dtype=torch.float32)
        v = torch.randn(1, sum(lens_k), h, d, device=DEVICE,
                        dtype=torch.float32)
        out, lse, seed_t, offset_t, _, _ = _run_forward(
            q, k, v, None, cu_q, cu_k, max_q, max_k, 1, scale)
        grad_out = torch.randn_like(out)
        dq, dk, dv, _ = _run_backward(
            grad_out, q, k, v, None, out, lse, seed_t, offset_t,
            cu_q, cu_k, max_q, max_k, 1, scale)
        torch.cuda.synchronize()
        for bi in range(len(lens_q)):
            qs, qe = int(cu_q[bi]), int(cu_q[bi + 1])
            ks, ke = int(cu_k[bi]), int(cu_k[bi + 1])
            qb, kb, vb = q[:, qs:qe], k[:, ks:ke], v[:, ks:ke]
            gob = grad_out[:, qs:qe]
            ref_out, ref_lse = _ref_forward(qb, kb, vb, None, 1, scale)
            out_err = (
                out[:, qs:qe].transpose(1, 2).double() - ref_out
            ).abs().max().item()
            self.assertLessEqual(
                out_err, F32_FWD_ATOL, f"f32 varlen b={bi} out_err={out_err}")
            lse_err = (
                lse[bi, :, :qe - qs].double() - ref_lse
            ).abs().max().item()
            self.assertLessEqual(
                lse_err, F32_LSE_ATOL, f"f32 varlen b={bi} lse_err={lse_err}")
            ref_dq, ref_dk, ref_dv = _ref_backward(
                qb, kb, vb, gob, None, 1, scale)
            for name, got, ref in (
                    ("dq", dq[:, qs:qe], ref_dq),
                    ("dk", dk[:, ks:ke], ref_dk),
                    ("dv", dv[:, ks:ke], ref_dv)):
                err = (
                    got.transpose(1, 2).double() - ref
                ).abs().max().item()
                self.assertLessEqual(
                    err, F32_BWD_ATOL, f"f32 varlen b={bi} {name}_err={err}")

    def test_f32_head_dim_v_mismatch(self):
        # Forward and backward support head_dim_v != head_dim for f32 (used by
        # nested SDPA).
        b, h, m, n = 1, 2, 33, 65
        for head_dim, head_dim_v in ((64, 32), (64, 96), (128, 64),
                                     (32, 96), (8, 16), (32, 24),
                                     (16, 4), (4, 16), (24, 20)):
            torch.manual_seed(863)
            scale = 1.0 / math.sqrt(head_dim)
            q = torch.randn(b, m, h, head_dim, device=DEVICE,
                            dtype=torch.float32)
            k = torch.randn(b, n, h, head_dim, device=DEVICE,
                            dtype=torch.float32)
            v = torch.randn(b, n, h, head_dim_v, device=DEVICE,
                            dtype=torch.float32)
            out, lse, seed_t, offset_t, _, _ = _run_forward(
                q, k, v, None, None, None, None, None, 0, scale)
            torch.cuda.synchronize()
            tag = f"f32 D={head_dim} Dv={head_dim_v}"
            self.assertEqual(tuple(out.shape), (b, m, h, head_dim_v), tag)
            ref_out, ref_lse = _ref_forward(q, k, v, None, 0, scale)
            out_err = (
                out.transpose(1, 2).double() - ref_out
            ).abs().max().item()
            self.assertLessEqual(out_err, F32_FWD_ATOL,
                                 f"{tag} out_err={out_err}")
            lse_err = (
                lse[:, :, :m].double() - ref_lse
            ).abs().max().item()
            self.assertLessEqual(lse_err, F32_LSE_ATOL,
                                 f"{tag} lse_err={lse_err}")

            # Backward reference.
            grad_out = torch.randn_like(out)
            dq, dk, dv, db = _run_backward(
                grad_out, q, k, v, None, out, lse, seed_t, offset_t,
                None, None, m, n, 0, scale)
            torch.cuda.synchronize()
            self.assertEqual(tuple(dq.shape), (b, m, h, head_dim), tag)
            self.assertEqual(tuple(dk.shape), (b, n, h, head_dim), tag)
            self.assertEqual(tuple(dv.shape), (b, n, h, head_dim_v), tag)
            self.assertTrue(db is None or not db.defined(), tag)
            ref_dq, ref_dk, ref_dv = _ref_backward(
                q, k, v, grad_out, None, 0, scale)
            for name, got, ref in (("dq", dq, ref_dq), ("dk", dk, ref_dk),
                                   ("dv", dv, ref_dv)):
                err = (
                    got.transpose(1, 2).double() - ref
                ).abs().max().item()
                self.assertLessEqual(err, F32_BWD_ATOL,
                                     f"{tag} {name}_err={err}")

            # Autograd path.
            qa = q.detach().clone().requires_grad_(True)
            ka = k.detach().clone().requires_grad_(True)
            va = v.detach().clone().requires_grad_(True)
            aout, _, _, _, _, _ = _run_forward(
                qa, ka, va, None, None, None, None, None, 0, scale)
            ga_q, ga_k, ga_v = torch.autograd.grad(aout, (qa, ka, va),
                                                   grad_out)
            torch.cuda.synchronize()
            for name, a, r in (("dq", ga_q, dq), ("dk", ga_k, dk),
                               ("dv", ga_v, dv)):
                self.assertTrue(torch.equal(a, r),
                                f"{tag} autograd {name} differs")

        # 16-bit kernels still require head_dim == head_dim_v.
        for dtype in DTYPES:
            q = torch.randn(b, m, h, 64, device=DEVICE, dtype=dtype)
            k = torch.randn(b, n, h, 64, device=DEVICE, dtype=dtype)
            v = torch.randn(b, n, h, 32, device=DEVICE, dtype=dtype)
            with self.assertRaisesRegex(RuntimeError, "head_dim"):
                _run_forward(q, k, v)

    def test_backward_shared_storage_head_dim_v_mismatch(self):
        # float32 supports head_dim_v != head_dim, but shared_storage_dqdkdv
        # allocates dK/dV with the same width as Q/K; mismatched V must be
        # rejected instead of returning a wrong-shaped grad_v.
        b, h, m, n = 1, 2, 33, 65
        d, dv = 64, 32
        torch.manual_seed(864)
        scale = 1.0 / math.sqrt(d)
        q = torch.randn(b, m, h, d, device=DEVICE, dtype=torch.float32)
        k = torch.randn(b, n, h, d, device=DEVICE, dtype=torch.float32)
        v = torch.randn(b, n, h, dv, device=DEVICE, dtype=torch.float32)
        out, lse, seed_t, offset_t, _, _ = _run_forward(
            q, k, v, None, None, None, None, None, 0, scale)
        torch.cuda.synchronize()
        grad_out = torch.randn_like(out)
        with self.assertRaisesRegex(RuntimeError, "shared_storage_dqdkdv"):
            _run_backward(grad_out, q, k, v, None, out, lse, seed_t, offset_t,
                          None, None, m, n, 0, scale,
                          shared_storage_dqdkdv=True)

    def test_f32_sdpa_forward_backward(self):
        b, h, m, n, d = 1, 2, 33, 65, 64
        torch.manual_seed(871)
        scale = 1.0 / math.sqrt(d)
        q = torch.randn(b, h, m, d, device=DEVICE, dtype=torch.float32,
                        requires_grad=True)
        k = torch.randn(b, h, n, d, device=DEVICE, dtype=torch.float32,
                        requires_grad=True)
        v = torch.randn(b, h, n, d, device=DEVICE, dtype=torch.float32,
                        requires_grad=True)
        base_bias = torch.randn(b, h, m, n, device=DEVICE,
                                dtype=torch.float32)
        bias = base_bias.clone().requires_grad_(True)
        qr = q.detach().double().requires_grad_(True)
        kr = k.detach().double().requires_grad_(True)
        vr = v.detach().double().requires_grad_(True)
        br = base_bias.detach().double().requires_grad_(True)
        with torch.nn.attention.sdpa_kernel(
                [torch.nn.attention.SDPBackend.MATH]):
            out_ref = torch.nn.functional.scaled_dot_product_attention(
                qr, kr, vr, attn_mask=br, is_causal=False, scale=scale)
        with torch.nn.attention.sdpa_kernel(
                [torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION]):
            out = torch.nn.functional.scaled_dot_product_attention(
                q, k, v, attn_mask=bias, is_causal=False, scale=scale)
        torch.cuda.synchronize()
        out_err = (out.double() - out_ref).abs().max().item()
        self.assertLessEqual(out_err, F32_FWD_ATOL, f"f32 sdpa out={out_err}")
        grad_out = torch.randn_like(out)
        # SDPA math reference expects the same dense bias grad.
        (dq_r, dk_r, dv_r, db_r) = torch.autograd.grad(
            out_ref, (qr, kr, vr, br), grad_out.double())
        dq, dk, dv, db = torch.autograd.grad(out, (q, k, v, bias), grad_out)
        for name, got, ref in (("dq", dq, dq_r), ("dk", dk, dk_r),
                               ("dv", dv, dv_r), ("db", db, db_r)):
            err = (got.double() - ref).abs().max().item()
            self.assertLessEqual(
                err, F32_BWD_ATOL, f"f32 sdpa {name}_err={err}")

    def test_f32_sdpa_padded_head_dim_forward_backward(self):
        # Regression for upstream test_transformers.py: head_dim 4 (d_model 12 /
        # nhead 3) and head_dim_v 24 (pytorch#176767) must run on the
        # EFFICIENT_ATTENTION backend alone (MATH disabled), forward and backward.
        for (b, h, m, n, d, dv) in ((2, 3, 7, 5, 4, 4), (1, 1, 16, 16, 32, 24),
                                    (1, 2, 33, 65, 24, 20)):
            torch.manual_seed(873)
            scale = 1.0 / math.sqrt(d)
            q = torch.randn(b, h, m, d, device=DEVICE, dtype=torch.float32,
                            requires_grad=True)
            k = torch.randn(b, h, n, d, device=DEVICE, dtype=torch.float32,
                            requires_grad=True)
            v = torch.randn(b, h, n, dv, device=DEVICE, dtype=torch.float32,
                            requires_grad=True)
            qr = q.detach().double().requires_grad_(True)
            kr = k.detach().double().requires_grad_(True)
            vr = v.detach().double().requires_grad_(True)
            with torch.nn.attention.sdpa_kernel(
                    [torch.nn.attention.SDPBackend.MATH]):
                out_ref = torch.nn.functional.scaled_dot_product_attention(
                    qr, kr, vr, is_causal=True, scale=scale)
            with torch.nn.attention.sdpa_kernel(
                    [torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION]):
                out = torch.nn.functional.scaled_dot_product_attention(
                    q, k, v, is_causal=True, scale=scale)
            torch.cuda.synchronize()
            tag = f"f32 sdpa D={d} Dv={dv}"
            self.assertEqual(tuple(out.shape), (b, h, m, dv), tag)
            out_err = (out.double() - out_ref).abs().max().item()
            self.assertLessEqual(out_err, F32_FWD_ATOL, f"{tag} out={out_err}")
            # One shared grad_out (contiguous, generated from the MATH output)
            # so both backends solve the same adjoint problem.
            grad_out = torch.randn_like(out_ref)
            (dq_r, dk_r, dv_r) = torch.autograd.grad(
                out_ref, (qr, kr, vr), grad_out)
            dq, dk, dv = torch.autograd.grad(
                out, (q, k, v), grad_out.float())
            for name, got, ref in (("dq", dq, dq_r), ("dk", dk, dk_r),
                                   ("dv", dv, dv_r)):
                err = (got.double() - ref).abs().max().item()
                self.assertLessEqual(
                    err, F32_BWD_ATOL, f"{tag} {name}_err={err}")

    def test_num_splits_key_bitwise(self):
        b, h, m, n, d = 1, 2, 33, 65, 64
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            torch.manual_seed(881)
            scale = 1.0 / math.sqrt(d)
            q = torch.randn(b, m, h, d, device=DEVICE, dtype=dtype)
            k = torch.randn(b, n, h, d, device=DEVICE, dtype=dtype)
            v = torch.randn(b, n, h, d, device=DEVICE, dtype=dtype)
            bias = _make_bias("full", b, h, m, n, dtype)
            out, lse, seed_t, offset_t, _, _ = _run_forward(
                q, k, v, bias, None, None, None, None, 1, scale)
            grad_out = torch.randn_like(out)
            base = _run_backward(
                grad_out, q, k, v, bias, out, lse, seed_t, offset_t,
                None, None, m, n, 1, scale, bias_requires_grad=True)
            torch.cuda.synchronize()
            for splits in (0, 1):
                got = _run_backward(
                    grad_out, q, k, v, bias, out, lse, seed_t, offset_t,
                    None, None, m, n, 1, scale, num_splits_key=splits,
                    bias_requires_grad=True)
                torch.cuda.synchronize()
                for name, x, y in zip(("dq", "dk", "dv", "db"), base, got):
                    self.assertTrue(
                        torch.equal(x, y),
                        f"dtype={dtype} splits={splits} {name} differ")
            # split-K is not implemented: values other than 0/1 are rejected.
            for splits in (2, 4, 8, -1):
                with self.assertRaisesRegex(RuntimeError, "num_splits_key"):
                    _run_backward(
                        grad_out, q, k, v, bias, out, lse, seed_t, offset_t,
                        None, None, m, n, 1, scale, num_splits_key=splits,
                        bias_requires_grad=True)

    def test_deterministic_mode(self):
        b, h, m, n, d = 1, 2, 17, 33, 64
        torch.manual_seed(891)
        scale = 1.0 / math.sqrt(d)
        q = torch.randn(b, m, h, d, device=DEVICE, dtype=torch.float16)
        k = torch.randn(b, n, h, d, device=DEVICE, dtype=torch.float16)
        v = torch.randn(b, n, h, d, device=DEVICE, dtype=torch.float16)
        out, lse, seed_t, offset_t, _, _ = _run_forward(
            q, k, v, None, None, None, None, None, 0, scale)
        grad_out = torch.randn_like(out)
        try:
            torch.use_deterministic_algorithms(True)
            with self.assertRaisesRegex(RuntimeError, "non-deterministic"):
                _run_backward(
                    grad_out, q, k, v, None, out, lse, seed_t, offset_t,
                    None, None, m, n, 0, scale, num_splits_key=2)
            _run_backward(
                grad_out, q, k, v, None, out, lse, seed_t, offset_t,
                None, None, m, n, 0, scale)
            _run_backward(
                grad_out, q, k, v, None, out, lse, seed_t, offset_t,
                None, None, m, n, 0, scale, num_splits_key=1)
            torch.use_deterministic_algorithms(True, warn_only=True)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                # In warn_only mode the deterministic warning is emitted, then
                # the unsupported num_splits_key check still rejects > 1.
                with self.assertRaisesRegex(RuntimeError, "num_splits_key"):
                    _run_backward(
                        grad_out, q, k, v, None, out, lse, seed_t, offset_t,
                        None, None, m, n, 0, scale, num_splits_key=2)
            msgs = [str(w.message) for w in caught]
            if msgs:
                self.assertTrue(
                    any("non-deterministic" in m for m in msgs), msgs)
            res = _run_backward(
                grad_out, q, k, v, None, out, lse, seed_t, offset_t,
                None, None, m, n, 0, scale)
            torch.cuda.synchronize()
            self.assertTrue(all(t.is_cuda for t in res[:3]))
        finally:
            torch.use_deterministic_algorithms(False)

    def test_bias_requires_grad(self):
        b, h, m, n, d = 2, 2, 33, 97, 64
        modes = ("full", "bcast_b", "bcast_h", "bcast_m", "bcast_bh")
        for dtype, mask_type, mode in itertools.product(
                DTYPES, (0, 1, 2), modes):
            torch.manual_seed(901)
            scale = 1.0 / math.sqrt(d)
            q = torch.randn(b, m, h, d, device=DEVICE, dtype=dtype)
            k = torch.randn(b, n, h, d, device=DEVICE, dtype=dtype)
            v = torch.randn(b, n, h, d, device=DEVICE, dtype=dtype)
            bias = _make_bias(mode, b, h, m, n, dtype)
            out, lse, seed_t, offset_t, _, _ = _run_forward(
                q, k, v, bias, None, None, None, None, mask_type, scale)
            grad_out = torch.randn_like(out)
            dq, dk, dv, db = _run_backward(
                grad_out, q, k, v, bias, out, lse, seed_t, offset_t,
                None, None, m, n, mask_type, scale, bias_requires_grad=True)
            torch.cuda.synchronize()
            tag = f"bias_grad dtype={dtype} mask={mask_type} mode={mode}"
            self.assertIsNotNone(db, tag)
            self.assertEqual(tuple(db.shape), (b, h, m, n), tag)
            self.assertEqual(db.stride(-1), 1, tag)
            # Last dim is padded to a multiple of 16 elements.
            self.assertEqual(db.stride(2) % 16, 0, tag)
            ref_db = _ref_grad_bias(q, k, v, grad_out, bias, mask_type, scale)
            err = (db.double() - ref_db).abs().max().item()
            self.assertLessEqual(err, BWD_ATOL, f"{tag} db_err={err}")

    def test_cuda_graph_capture_dropout(self):
        b, h, m, n, d = 1, 2, 17, 33, 64
        dtype = torch.float16
        torch.manual_seed(911)
        scale = 1.0 / math.sqrt(d)
        q = torch.randn(b, m, h, d, device=DEVICE, dtype=dtype)
        k = torch.randn(b, n, h, d, device=DEVICE, dtype=dtype)
        v = torch.randn(b, n, h, d, device=DEVICE, dtype=dtype)
        p = 0.25

        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            _run_forward(q, k, v, None, None, None, None, None, 0, scale,
                         dropout_p=p)
        torch.cuda.current_stream().wait_stream(s)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            torch.rand_like(q)  # non-zero intragraph RNG offset
            out, lse, seed_t, offset_t, _, _ = _run_forward(
                q, k, v, None, None, None, None, None, 0, scale, dropout_p=p)
        for t in (out, lse, seed_t, offset_t):
            self.assertTrue(t.is_cuda, "captured outputs must be on cuda")
        g.replay()
        out_first = out.clone()
        g.replay()
        torch.cuda.synchronize()
        self.assertFalse(torch.equal(out_first, out))
        seed = int(seed_t.item())
        offset = int(offset_t.item())
        z = _dropout_z(seed, offset, b, h, m, n, p, DEVICE)
        out_c = out.clone()
        lse_c = lse.clone()
        ref_out, ref_lse = _ref_forward(q, k, v, None, 0, scale, z=z)
        out_err = (
            out_c.transpose(1, 2).double() - ref_out
        ).abs().max().item()
        self.assertLessEqual(out_err, FWD_ATOL, f"graph out_err={out_err}")
        lse_err = (
            lse_c[:, :, :m].double() - ref_lse
        ).abs().max().item()
        self.assertLessEqual(lse_err, LSE_ATOL, f"graph lse_err={lse_err}")
        grad_out = torch.randn_like(out_c)
        dq, dk, dv, _ = _run_backward(
            grad_out, q, k, v, None, out_c, lse_c, seed_t, offset_t,
            None, None, m, n, 0, scale, dropout_p=p)
        torch.cuda.synchronize()
        ref_dq, ref_dk, ref_dv = _ref_backward(
            q, k, v, grad_out, None, 0, scale, z=z)
        for name, got, ref in (("dq", dq, ref_dq), ("dk", dk, ref_dk),
                               ("dv", dv, ref_dv)):
            err = (
                got.transpose(1, 2).double() - ref
            ).abs().max().item()
            self.assertLessEqual(err, BWD_ATOL, f"graph bwd {name}_err={err}")

        # p=0 capture: outputs on cuda and replays bitwise identical.
        g0 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g0):
            out0, lse0, seed0, offset0, _, _ = _run_forward(
                q, k, v, None, None, None, None, None, 0, scale)
        for t in (out0, lse0, seed0, offset0):
            self.assertTrue(t.is_cuda, "captured p=0 outputs must be on cuda")
        g0.replay()
        out0_first = out0.clone()
        g0.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(out0_first, out0))


@unittest.skipUnless(
    torch.cuda.device_count() >= 2, "needs at least 2 CUDA devices")
class TestMemEffCutlass3DeviceMismatch(unittest.TestCase):
    """Tensors on a device other than query's must fail fast with a clear error.

    The kernels receive raw device pointers under CUDAGuard(query.device()), so
    a cross-device tensor would otherwise be dereferenced on the wrong device.
    The generated CUDA wrapper already rejects most tensor arguments before the
    kernel ("Expected all tensors to be on the same device"), but it does not
    cover seqlen_k (forward/backward) nor cu_seqlens_q/k in the backward, which
    is why the kernel-side checks exist. Both messages are accepted here.

    The philox seed/offset tensors are special: outside CUDA graph capture they
    live on CPU by contract and are read on the host, so only the captured
    path (kernel dereferences the device pointers) requires the query device.
    """

    def _inputs(self, device, varlen=False):
        h, d = 2, 64
        dtype = torch.float16
        torch.manual_seed(843)
        if varlen:
            lens_q, lens_k = [9, 17], [13, 19]
            cu_q = torch.tensor([0] + list(itertools.accumulate(lens_q)),
                                dtype=torch.int32, device=device)
            cu_k = torch.tensor([0] + list(itertools.accumulate(lens_k)),
                                dtype=torch.int32, device=device)
            m, n = sum(lens_q), sum(lens_k)
        else:
            cu_q = cu_k = None
            m, n = 17, 23
        q = torch.randn(1, m, h, d, device=device, dtype=dtype)
        k = torch.randn(1, n, h, d, device=device, dtype=dtype)
        v = torch.randn(1, n, h, d, device=device, dtype=dtype)
        bias = None
        if not varlen:
            bias = torch.randn(1, h, m, n, device=device, dtype=dtype)
        return (q, k, v, bias, cu_q, cu_k, m, n, 1.0 / math.sqrt(d))

    def _assert_rejected(self, names, fn, *args, **kwargs):
        # names: acceptable spellings of the offending tensor in the message
        # (the wrapper uses the schema argument name, the kernel check uses
        # the user-facing name).
        with self.assertRaisesRegex(RuntimeError, "same device") as ctx:
            fn(*args, **kwargs)
        msg = str(ctx.exception)
        self.assertTrue(
            any(name in msg for name in names),
            f"error message should name one of {names}, got: {msg}")

    def _check_forward_rejected(self, names, **tensors):
        args = list(self._inputs(DEVICE, varlen=tensors.pop("varlen", False)))
        for key, val in tensors.items():
            args[{"k": 1, "v": 2, "bias": 3, "cu_q": 4, "cu_k": 5}[key]] = val
        q, k, v, bias, cu_q, cu_k, m, n, scale = args
        max_q, max_k = (m, n) if cu_q is not None else (None, None)
        self._assert_rejected(
            names, _run_forward, q, k, v, bias, cu_q, cu_k, max_q, max_k, 0,
            scale)

    def test_forward_tensors_on_other_device(self):
        other = "cuda:1"
        _, k, v, bias, *_ = self._inputs(DEVICE)
        for names, kwargs in [
            (("key",), dict(k=k.to(other))),
            (("value",), dict(v=v.to(other))),
            (("attn_bias", "bias"), dict(bias=bias.to(other))),
        ]:
            with self.subTest(tensor=names[0]):
                self._check_forward_rejected(names, **kwargs)

    def test_forward_varlen_tensors_on_other_device(self):
        other = "cuda:1"
        *_, cu_q, cu_k, m, n, scale = self._inputs(DEVICE, varlen=True)
        for names, kwargs in [
            (("cu_seqlens_q",), dict(cu_q=cu_q.to(other))),
            (("cu_seqlens_k",), dict(cu_k=cu_k.to(other))),
        ]:
            with self.subTest(tensor=names[0]):
                self._check_forward_rejected(names, varlen=True, **kwargs)
        q, k, v, *_ = self._inputs(DEVICE, varlen=True)
        sk = torch.tensor([13, 19], dtype=torch.int32, device=other)
        self._assert_rejected(
            ("seqlen_k",), _run_forward, q, k, v, None, cu_q, cu_k, m, n, 0,
            scale, seqlen_k=sk)

    def test_backward_tensors_on_other_device(self):
        other = "cuda:1"
        q, k, v, bias, _, _, m, n, scale = self._inputs(DEVICE)
        out, lse, seed_t, offset_t, _, _ = _run_forward(
            q, k, v, bias, None, None, None, None, 0, scale)
        torch.cuda.synchronize()
        grad_out = torch.randn_like(out)
        cases = {
            ("grad_out",): (grad_out.to(other), q, k, v, bias, out, lse),
            ("key",): (grad_out, q, k.to(other), v, bias, out, lse),
            ("value",): (grad_out, q, k, v.to(other), bias, out, lse),
            ("out",): (grad_out, q, k, v, bias, out.to(other), lse),
            ("attn_bias", "bias"): (
                grad_out, q, k, v, bias.to(other), out, lse),
            ("logsumexp",): (grad_out, q, k, v, bias, out, lse.to(other)),
        }
        for names, args in cases.items():
            with self.subTest(tensor=names[0]):
                self._assert_rejected(
                    names, _run_backward, *args, seed_t, offset_t,
                    None, None, m, n, 0, scale)

    def test_backward_varlen_tensors_on_other_device(self):
        other = "cuda:1"
        q, k, v, _, cu_q, cu_k, m, n, scale = self._inputs(DEVICE, varlen=True)
        out, lse, seed_t, offset_t, _, _ = _run_forward(
            q, k, v, None, cu_q, cu_k, m, n, 0, scale)
        torch.cuda.synchronize()
        grad_out = torch.randn_like(out)
        sk = torch.tensor([13, 19], dtype=torch.int32, device=DEVICE)
        for names, args in (
            (("cu_seqlens_q",), (cu_q.to(other), cu_k, sk)),
            (("cu_seqlens_k",), (cu_q, cu_k.to(other), sk)),
            (("seqlen_k",), (cu_q, cu_k, sk.to(other))),
        ):
            with self.subTest(tensor=names[0]):
                self._assert_rejected(
                    names, _run_backward, grad_out, q, k, v, None, out, lse,
                    seed_t, offset_t, args[0], args[1], m, n, 0, scale,
                    seqlen_k=args[2])

    def test_same_device_still_accepted(self):
        # Guard against an over-eager check: identical inputs on one device
        # still run forward+backward.
        q, k, v, bias, _, _, m, n, scale = self._inputs(DEVICE)
        out, lse, seed_t, offset_t, _, _ = _run_forward(
            q, k, v, bias, None, None, None, None, 0, scale)
        torch.cuda.synchronize()
        grad_out = torch.randn_like(out)
        dq, dk, dv, _ = _run_backward(
            grad_out, q, k, v, bias, out, lse, seed_t, offset_t,
            None, None, m, n, 0, scale)
        self.assertEqual(dq.device, q.device)
        self.assertEqual(dk.device, q.device)
        self.assertEqual(dv.device, q.device)

    def test_captured_dropout_philox_on_other_device(self):
        other = "cuda:1"
        q, k, v, _, _, _, m, n, scale = self._inputs(DEVICE)
        p = 0.25
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            _run_forward(q, k, v, None, None, None, None, None, 0, scale,
                         dropout_p=p)
        torch.cuda.current_stream().wait_stream(s)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out, lse, seed_t, offset_t, _, _ = _run_forward(
                q, k, v, None, None, None, None, None, 0, scale, dropout_p=p)
        self.assertTrue(seed_t.is_cuda and offset_t.is_cuda)
        grad_out = torch.randn_like(out)
        seed_other = seed_t.to(other)
        offset_other = offset_t.to(other)

        # Outside capture the seed/offset are read on the host, so tensors on
        # another device are still accepted.
        dq, dk, dv, _ = _run_backward(
            grad_out, q, k, v, None, out, lse, seed_other, offset_other,
            None, None, m, n, 0, scale, dropout_p=p)
        torch.cuda.synchronize()
        self.assertTrue(bool(torch.isfinite(dq).all().item()))

        # Inside capture the kernel dereferences the device pointers, so a
        # tensor on another device must be rejected before the launch.
        for names, seed_arg, offset_arg in (
                (("philox_seed",), seed_other, offset_t),
                (("philox_offset",), seed_t, offset_other),
                (("philox_seed",), seed_other, offset_other)):
            with self.subTest(tensor="/".join(names)):
                g2 = torch.cuda.CUDAGraph()
                with self.assertRaisesRegex(
                        RuntimeError, "same device") as ctx:
                    with torch.cuda.graph(g2):
                        _run_backward(
                            grad_out, q, k, v, None, out, lse, seed_arg,
                            offset_arg, None, None, m, n, 0, scale, dropout_p=p)
                msg = str(ctx.exception)
                self.assertTrue(
                    any(name in msg for name in names),
                    f"error message should name one of {names}, got: {msg}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
