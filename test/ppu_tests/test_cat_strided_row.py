"""Tests for the PPU strided-row fast path of aten::cat (PPUCat.cu).

Covers admitted layouts/dtypes (exact results), rejection cases, non-default
streams, CUDA graph capture fallback, and separate-process ON/OFF routing of
the cached PYTORCH_DISABLE_PPU_CAT_OPT kill switch.
"""
import os
import subprocess
import sys

import torch
from torch.testing._internal.common_device_type import (
    instantiate_device_type_tests,
    onlyCUDA,
)
from torch.testing._internal.common_utils import (
    parametrize,
    run_tests,
    TestCase,
)


DISABLE_OPT = "PYTORCH_DISABLE_PPU_CAT_OPT"
INPUT_DTYPES = [torch.bfloat16, torch.float16, torch.float32]


def strided_view(shape, strides, device, dtype):
    count = 1 + sum((s - 1) * st for s, st in zip(shape, strides))
    storage = torch.arange(count, dtype=torch.float32, device=device)
    storage = storage.remainder(251).to(dtype)
    return storage.as_strided(shape, strides)


class TestCatStridedRow(TestCase):
    def check_cat(self, tensors, dim):
        expected = torch.cat([t.cpu() for t in tensors], dim=dim)
        result = torch.cat(tensors, dim=dim)
        self.assertEqual(result, expected.to(result.device), atol=0, rtol=0)
        return result

    def test_strided_and_broadcast(self, device):
        for dtype in INPUT_DTYPES:
            # >= 65536 output elements, strided slice + stride-0 broadcast.
            a = strided_view([1024, 128], [256, 1], device, dtype)
            b = strided_view([1024, 64], [0, 1], device, dtype)
            self.check_cat([a, b], -1)
            # Two strided slices (trace pattern 2).
            c = strided_view([1024, 128], [192, 1], device, dtype)
            d = strided_view([1024, 128], [128, 1], device, dtype)
            self.check_cat([c, d], -1)
            # 4D with size-1 leading dims and broadcast (trace pattern 1).
            e = strided_view([512, 1, 8, 128], [1024, 1024, 256, 1], device, dtype)
            f = strided_view([512, 1, 8, 64], [64, 64, 0, 1], device, dtype)
            self.check_cat([e, f], -1)

    def test_misaligned_and_odd_width(self, device):
        for dtype in INPUT_DTYPES:
            # Odd total width -> generic kernel with byte tails.
            a = strided_view([1024, 96], [192, 1], device, dtype)
            b = strided_view([1024, 33], [0, 1], device, dtype)
            self.check_cat([a, b], -1)
            # Width-aligned inputs; only the base pointer is misaligned. A
            # missed base check would route to the vector kernel and fail on
            # a misaligned 16B access (odd widths alone cannot catch this).
            flat = torch.randn(1024 * 128 + 8, device=device, dtype=dtype)
            base_misaligned = flat[1:].as_strided([1024, 128], [128, 1])
            aligned = strided_view([1024, 128], [256, 1], device, dtype)
            self.check_cat([base_misaligned, aligned], -1)
            # Width-aligned inputs with aligned bases; only the row stride is
            # misaligned.
            c = strided_view([1024, 128], [130, 1], device, dtype)
            self.check_cat([c, aligned], -1)

    @onlyCUDA
    def test_extra_dtypes(self, device):
        if not getattr(torch.version, "ppu", None):
            self.skipTest("requires a USE_PPU build")
        for dtype in (torch.float8_e4m3fn, torch.int64, torch.int32,
                      torch.uint8, torch.bool, torch.complex64):
            a = strided_view([512, 128], [256, 1], device, dtype)
            b = strided_view([512, 64], [0, 1], device, dtype)
            self.check_cat([a, b], -1)

    def test_empty_and_tiny(self, device):
        for dtype in INPUT_DTYPES:
            a = strided_view([8, 128], [256, 1], device, dtype)
            b = strided_view([8, 64], [0, 1], device, dtype)
            self.check_cat([a, b], -1)  # tiny: no minimum-size gate
            empty = torch.empty(8, 0, device=device, dtype=dtype)
            self.check_cat([a, empty], -1)
            self.check_cat([empty, b], -1)

    def test_rejections_still_correct(self, device):
        dtype = torch.bfloat16
        a = torch.randn(64, 128, device=device, dtype=dtype)
        b = torch.randn(64, 96, device=device, dtype=dtype)
        # Fully contiguous -> native vectorized path.
        self.check_cat([a, b], -1)
        # Non-last dim.
        self.check_cat([torch.randn(64, 128, device=device, dtype=dtype),
                        torch.randn(96, 128, device=device, dtype=dtype)], 0)
        # Single input.
        self.check_cat([a], -1)
        # Highly skewed widths (4096 vs 8) -> native fallback.
        wide = strided_view([1024, 4096], [8192, 1], device, dtype)
        narrow = strided_view([1024, 8], [0, 1], device, dtype)
        self.check_cat([wide] + [narrow] * 7, -1)
        # Output aliasing an input storage (same storage, disjoint regions).
        storage = torch.randn(64 * 448, device=device, dtype=dtype)
        x = storage.as_strided([64, 128], [200, 1])
        y = storage[64 * 128:64 * 224].view(64, 96)
        out = storage[64 * 224:].view(64, 224)
        expected = torch.cat([x.cpu(), y.cpu()], dim=-1)
        torch.cat([x, y], dim=-1, out=out)
        self.assertEqual(out, expected.to(device), atol=0, rtol=0)

    @onlyCUDA
    def test_non_default_stream(self, device):
        if not getattr(torch.version, "ppu", None):
            self.skipTest("requires a USE_PPU build")
        dtype = torch.bfloat16
        a = strided_view([1024, 128], [256, 1], device, dtype)
        b = strided_view([1024, 64], [0, 1], device, dtype)
        expected = torch.cat([a.cpu(), b.cpu()], dim=-1).to(device)
        stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(stream):
            result = torch.cat([a, b], dim=-1)
        stream.synchronize()
        self.assertEqual(result, expected, atol=0, rtol=0)

    @onlyCUDA
    def test_graph_capture_fallback(self, device):
        if not getattr(torch.version, "ppu", None):
            self.skipTest("requires a USE_PPU build")
        prop = torch.cuda.get_device_properties(device)
        if (prop.major, prop.minor) not in ((8, 9), (9, 0)):
            self.skipTest("requires PPU 890/900")
        if (
            torch.profiler.ProfilerActivity.CUDA
            not in torch.profiler.supported_activities()
        ):
            self.skipTest("requires CUDA kernel tracing")
        dtype = torch.bfloat16
        a = strided_view([1024, 128], [256, 1], device, dtype)
        b = strided_view([1024, 64], [0, 1], device, dtype)
        expected = torch.cat([a.cpu(), b.cpu()], dim=-1).to(device)
        # Warm up allocations outside capture, and prove the same inputs hit
        # the fast path in eager mode; otherwise the capture assertion below
        # would pass vacuously on inputs that never qualify.
        torch.cat([a, b], dim=-1)
        torch.cuda.synchronize()
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CUDA]
        ) as prof:
            torch.cat([a, b], dim=-1)
            torch.cuda.synchronize()
        eager_names = [e.name for e in prof.events()]
        self.assertTrue(any("ppu_cat_row_" in n for n in eager_names), eager_names)
        graph = torch.cuda.CUDAGraph()
        # Correct replay alone cannot prove the capture guard: without it the
        # graph would still replay correctly while leaking pinned metadata.
        # Assert routing on replay instead: the graph baked at capture time
        # must contain the native cat kernel, never ppu_cat_row_*.
        with torch.cuda.graph(graph):
            result = torch.cat([a, b], dim=-1)
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CUDA]
        ) as prof:
            graph.replay()
            torch.cuda.synchronize()
        names = [e.name for e in prof.events()]
        self.assertFalse(any("ppu_cat_row_" in n for n in names), names)
        self.assertTrue(any("CatArrayBatchedCopy" in n for n in names), names)
        self.assertEqual(result, expected, atol=0, rtol=0)

    @onlyCUDA
    def test_pinned_oom_fallback(self, device):
        if not getattr(torch.version, "ppu", None):
            self.skipTest("requires a USE_PPU build")
        prop = torch.cuda.get_device_properties(device)
        if (prop.major, prop.minor) not in ((8, 9), (9, 0)):
            self.skipTest("requires PPU 890/900")
        # The pinned allocator reports cudaHostAlloc failures as
        # AcceleratorError (via C10_CUDA_CHECK), not OutOfMemoryError; the
        # fast path must still fall back to the native cat.
        script = r'''
import resource
resource.setrlimit(resource.RLIMIT_MEMLOCK, (65536, 65536))
import torch
def strided(shape, strides, dtype):
    n = 1 + sum((s - 1) * st for s, st in zip(shape, strides))
    return torch.arange(n, device="cuda", dtype=torch.float32).remainder(251).to(dtype).as_strided(shape, strides)
a = strided([1024, 128], [256, 1], torch.bfloat16)
b = strided([1024, 64], [0, 1], torch.bfloat16)
expected = torch.cat([a.cpu(), b.cpu()], dim=-1)
out = torch.cat([a, b], dim=-1)
assert torch.equal(out.cpu(), expected), "mismatch under pinned-memory exhaustion"
print("PINNED_OOM_FALLBACK_PASS")
'''
        env = os.environ.copy()
        env.pop(DISABLE_OPT, None)  # opt ON: the fallback must absorb the failure
        index = torch.device(device).index
        if index is None:
            index = torch.cuda.current_device()
        visible = env.get("CUDA_VISIBLE_DEVICES")
        env["CUDA_VISIBLE_DEVICES"] = visible.split(",")[index] if visible else str(index)
        result = subprocess.run(
            [sys.executable, "-c", script], env=env, capture_output=True,
            text=True, timeout=180,
        )
        self.assertEqual(result.returncode, 0, msg=result.stdout + result.stderr)
        self.assertIn("PINNED_OOM_FALLBACK_PASS", result.stdout)

    @onlyCUDA
    @parametrize("disabled", [False, True])
    def test_routing(self, device, disabled):
        if not getattr(torch.version, "ppu", None):
            self.skipTest("requires a USE_PPU build")
        prop = torch.cuda.get_device_properties(device)
        if (prop.major, prop.minor) not in ((8, 9), (9, 0)):
            self.skipTest("requires PPU 890/900")
        if (
            torch.profiler.ProfilerActivity.CUDA
            not in torch.profiler.supported_activities()
        ):
            self.skipTest("requires CUDA kernel tracing")
        script = r'''
import torch
def run(inputs, dim, expected_fast, out=None):
    for _ in range(3):
        torch.cat(inputs, dim=dim, out=out)
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as p:
        torch.cat(inputs, dim=dim, out=out)
        torch.cuda.synchronize()
    names = [e.name for e in p.events()]
    hit = any("ppu_cat_row_" in n for n in names)
    assert hit == expected_fast, (hit, expected_fast, names)
    if expected_fast:
        assert not any("CatArrayBatchedCopy" in n for n in names), names
expected = EXPECTED_FAST
def strided(shape, strides, dtype):
    n = 1 + sum((s - 1) * st for s, st in zip(shape, strides))
    return torch.arange(n, device="cuda", dtype=torch.float32).to(dtype).as_strided(shape, strides)
for dtype in (torch.bfloat16, torch.float16, torch.float32):
    a = strided([1024, 128], [256, 1], dtype)
    b = strided([1024, 64], [0, 1], dtype)
    run([a, b], -1, expected)                       # strided + broadcast
    run([a, strided([1024, 33], [0, 1], dtype)], -1, expected)  # generic kernel
    run([a, b.contiguous()], -1, expected)          # mixed contiguous/strided
    run([a.contiguous(), b.contiguous()], -1, False)  # all contiguous -> native
    run([a, strided([512, 128], [256, 1], dtype)], 0, False)  # non-last dim
    run([a], -1, False)                             # single input
    wide = strided([1024, 4096], [8192, 1], dtype)
    narrow = strided([1024, 8], [0, 1], dtype)
    run([wide] + [narrow] * 7, -1, False)           # skewed widths
    wide512 = strided([1024, 512], [1024, 1], dtype)
    run([wide512] + [narrow] * 31, -1, False)       # one wide + many narrow (ratio at old limit)
    flat = torch.arange(1024 * 128 + 8, device="cuda", dtype=torch.float32).to(dtype)
    aligned = strided([1024, 128], [256, 1], dtype)
    run([flat[1:].as_strided([1024, 128], [128, 1]), aligned], -1, expected)  # misaligned base only
    run([strided([1024, 128], [130, 1], dtype), aligned], -1, expected)       # misaligned stride only
# dtype parity with the native fallback: Shape.cu's non-contiguous dispatch
# omits Float8_e8m0fnu, so strided cat of it must raise with the opt ON too.
try:
    torch.cat([strided([64, 128], [256, 1], torch.float8_e8m0fnu),
               strided([64, 64], [0, 1], torch.float8_e8m0fnu)], dim=-1)
    raise SystemExit("e8m0fnu strided cat unexpectedly succeeded")
except RuntimeError:
    pass
storage = torch.arange(16384, dtype=torch.float32, device="cuda").to(torch.bfloat16)
run([storage.as_strided([64, 64], [129, 1]), storage[8192:12288].view(64, 64)], -1, expected)  # inputs share storage (read-only, ok)
big = torch.arange(64 * 448, dtype=torch.float32, device="cuda").to(torch.bfloat16)
run([big.as_strided([64, 128], [200, 1]), big[64 * 128:64 * 224].view(64, 96)], -1, False,
    out=big[64 * 224:].view(64, 224))  # out aliases input storage
print("ROUTING_PASS")
'''.replace("EXPECTED_FAST", repr(not disabled))
        env = os.environ.copy()
        env[DISABLE_OPT] = "1" if disabled else "0"
        index = torch.device(device).index
        if index is None:
            index = torch.cuda.current_device()
        visible = env.get("CUDA_VISIBLE_DEVICES")
        env["CUDA_VISIBLE_DEVICES"] = visible.split(",")[index] if visible else str(index)
        result = subprocess.run(
            [sys.executable, "-c", script], env=env, capture_output=True,
            text=True, timeout=180,
        )
        self.assertEqual(result.returncode, 0, msg=result.stdout + result.stderr)
        self.assertIn("ROUTING_PASS", result.stdout)


instantiate_device_type_tests(TestCatStridedRow, globals())

if __name__ == "__main__":
    run_tests()