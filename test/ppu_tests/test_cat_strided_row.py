"""Tests for the PPU strided-row fast path of aten::cat (PPUCat.cu).

Covers admitted layouts/dtypes (exact results), rejection cases, non-default
streams, CUDA graph capture fallback, and separate-process ON/OFF routing of
the cached PYTORCH_DISABLE_PPU_CAT_OPT kill switch.
"""
import os
import shutil
import subprocess
import sys
import tempfile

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


def cat_fast_path_disabled():
    if os.environ.get(DISABLE_OPT, "0") == "1":
        return True
    settings = torch._C._accelerator_getAllocatorSettings()
    for option in reversed("".join(settings.split()).split(",")):
        key, _, value = option.partition(":")
        if key in ("pinned_use_cuda_host_register", "pinned_use_hip_host_register"):
            return value == "True"
    return False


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

    @parametrize("dtype", INPUT_DTYPES)
    def test_multidim_row_indexing(self, device, dtype):
        shape = [32, 1, 6, 128]
        a = strided_view(shape, [1536, 17, 256, 1], device, dtype)
        b = strided_view([32, 1, 6, 64], [576, 3, 0, 1], device, dtype)
        self.check_cat([a, b], -1)
        self.check_cat([b[:-1], a[:-1]], -1)
        padded = strided_view(shape, [1552, 17, 256, 1], device, dtype)
        self.check_cat([padded, b], -1)
        outer_broadcast = strided_view(shape, [0, 17, 256, 1], device, dtype)
        self.check_cat([outer_broadcast, b], -1)
        fully_broadcast = strided_view(shape, [0, 17, 0, 1], device, dtype)
        self.check_cat([fully_broadcast, b], -1)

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
        if cat_fast_path_disabled():
            self.skipTest("requires the cat fast path enabled in eager mode")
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
        self.assertTrue(
            any("ppu_cat_row_vector" in n for n in eager_names), eager_names
        )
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
        if (
            torch.profiler.ProfilerActivity.CUDA
            not in torch.profiler.supported_activities()
        ):
            self.skipTest("requires CUDA kernel tracing")
        cc = os.environ.get("CC", "cc")
        if shutil.which(cc) is None:
            self.skipTest("requires a C compiler for the fault-injection shim")
        # RLIMIT_MEMLOCK does not constrain PPU pinned allocations.
        shim_src = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "fail_pinned_alloc.c"
        )
        with tempfile.TemporaryDirectory() as tmp:
            shim = os.path.join(tmp, "fail_pinned_alloc.so")
            build = subprocess.run(
                [cc, "-shared", "-fPIC", "-o", shim, shim_src, "-ldl"],
                capture_output=True, text=True,
            )
            self.assertEqual(build.returncode, 0, msg=build.stderr)
            common = r'''
import torch
def strided(shape, strides, dtype):
    n = 1 + sum((s - 1) * st for s, st in zip(shape, strides))
    return torch.arange(n, device="cuda", dtype=torch.float32).remainder(251).to(dtype).as_strided(shape, strides)
a = strided([1024, 128], [256, 1], torch.bfloat16)
b = strided([1024, 64], [0, 1], torch.bfloat16)
'''
            control_script = common + r'''
# Without injection the very same inputs must hit the fast path; otherwise
# the fallback assertions in the injected run would pass vacuously.
torch.cat([a, b], dim=-1)
torch.cuda.synchronize()
with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as p:
    torch.cat([a, b], dim=-1)
    torch.cuda.synchronize()
names = [e.name for e in p.events()]
assert any("ppu_cat_row_vector" in n for n in names), names
print("CONTROL_FASTPATH_PASS")
'''
            inject_script = common + r'''
import ctypes, os
shim = ctypes.CDLL(os.environ["PPU_SHIM_PATH"])
counter = shim.ppu_cuda_alloc_fails
counter.restype = ctypes.c_long
# Prove the injection is effective before trusting the fallback: a fresh
# small pinned allocation must fail, otherwise this test passes vacuously.
try:
    torch.empty(16, dtype=torch.long, pin_memory=True)
    raise SystemExit("fault injection ineffective: pinned alloc succeeded")
except RuntimeError:
    pass
expected = torch.cat([a.cpu(), b.cpu()], dim=-1)
torch.cat([a, b], dim=-1)
torch.cuda.synchronize()
# Assert the fallback routing and that this cat actually hit the injected
# allocation failure, not some earlier exit from the fast path.
with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as p:
    before = counter()
    out = torch.cat([a, b], dim=-1)
    torch.cuda.synchronize()
    after = counter()
assert after > before, "cat never triggered the injected pinned allocation failure"
names = [e.name for e in p.events()]
assert not any("ppu_cat_row_" in n for n in names), names
assert any("CatArrayBatchedCopy" in n for n in names), names
assert torch.equal(out.cpu(), expected), "mismatch under pinned-memory failure"
print("PINNED_OOM_FALLBACK_PASS")
'''
            env = os.environ.copy()
            env.pop(DISABLE_OPT, None)  # opt ON: the fallback must absorb the failure
            for key in (
                "PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_HIP_ALLOC_CONF", "PYTORCH_ALLOC_CONF"
            ):
                env.pop(key, None)
            env["PPU_SHIM_PATH"] = shim
            preload = env.get("LD_PRELOAD")
            env["LD_PRELOAD"] = shim + (":" + preload if preload else "")
            index = torch.device(device).index
            if index is None:
                index = torch.cuda.current_device()
            visible = env.get("CUDA_VISIBLE_DEVICES")
            env["CUDA_VISIBLE_DEVICES"] = visible.split(",")[index] if visible else str(index)
            # Control runs in its own process without injection: sharing one
            # process would leave the metadata block in the caching allocator's
            # free list, letting the injected cat reuse it and never call
            # cudaHostAlloc / cudaHostRegister at all.
            control_env = env.copy()
            control_env.pop("PPU_FAIL_PINNED_ALLOC", None)
            control = subprocess.run(
                [sys.executable, "-c", control_script], env=control_env,
                capture_output=True, text=True, timeout=300,
            )
            self.assertEqual(control.returncode, 0, msg=control.stdout + control.stderr)
            self.assertIn("CONTROL_FASTPATH_PASS", control.stdout)
            env["PPU_FAIL_PINNED_ALLOC"] = "1"
            result = subprocess.run(
                [sys.executable, "-c", inject_script], env=env, capture_output=True,
                text=True, timeout=300,
            )
            self.assertEqual(result.returncode, 0, msg=result.stdout + result.stderr)
            self.assertIn("PINNED_OOM_FALLBACK_PASS", result.stdout)

    @onlyCUDA
    @parametrize("disabled", [False, True])
    @parametrize("host_register", [False, True])
    def test_routing(self, device, disabled, host_register):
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
def run(inputs, dim, expected_fast, out=None, kernel=None):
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
        if kernel is not None:
            # Distinguish the vector and generic row kernels: a prefix-only
            # check cannot tell a missed alignment gate from a correct one.
            assert any("ppu_cat_row_" + kernel in n for n in names), names
    elif kernel is not None:
        assert any("CatArrayBatchedCopy" in n for n in names), names
expected = EXPECTED_FAST
def strided(shape, strides, dtype):
    n = 1 + sum((s - 1) * st for s, st in zip(shape, strides))
    return torch.arange(n, device="cuda", dtype=torch.float32).to(dtype).as_strided(shape, strides)
for dtype in (torch.bfloat16, torch.float16, torch.float32):
    a = strided([1024, 128], [256, 1], dtype)
    b = strided([1024, 64], [0, 1], dtype)
    run([a, b], -1, expected, kernel="vector_folded_index_compact_kernel")
    run([a, a], -1, expected, kernel="vector_folded_index_kernel")
    run([a, b, b], -1, expected, kernel="vector_folded_index_kernel")
    run([a[:2], b[:2]], -1, expected, kernel="vector_folded_index_kernel")  # one block each
    shape = [31, 1, 6, 128]
    inner_broadcast = strided([31, 1, 6, 64], [576, 3, 0, 1], dtype)
    folded = strided(shape, [1536, 17, 256, 1], dtype)
    run([inner_broadcast, folded], -1, expected, kernel="vector_folded_index_compact_kernel")
    padded = strided(shape, [1552, 17, 256, 1], dtype)
    run([padded, inner_broadcast], -1, expected, kernel="vector_kernel")
    outer_broadcast = strided(shape, [0, 17, 256, 1], dtype)
    run([outer_broadcast, inner_broadcast], -1, expected, kernel="vector_kernel")
    run([a, strided([1024, 33], [0, 1], dtype)], -1, expected, kernel="generic")
    run([a, b.contiguous()], -1, expected, kernel="vector")  # mixed contig/strided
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
    run([flat[1:].as_strided([1024, 128], [128, 1]), aligned], -1, expected, kernel="generic")  # misaligned base only
    run([strided([1024, 128], [130, 1], dtype), aligned], -1, expected, kernel="generic")       # misaligned stride only
# dtype parity with the native fallback: Shape.cu's non-contiguous dispatch
# omits shell dtypes such as Float8_e8m0fnu and UInt1..UInt7, so strided cat
# of them must raise with the opt ON too.
for dt in (torch.float8_e8m0fnu, torch.uint4):
    base = torch.empty(64 * 256 + 16, dtype=dt, device="cuda")
    try:
        torch.cat([base.as_strided([64, 128], [256, 1]),
                   base.as_strided([64, 64], [0, 1])], dim=-1)
        raise SystemExit(f"{dt} strided cat unexpectedly succeeded")
    except RuntimeError:
        pass
# Float4_e2m1fn_x2 IS in the native dispatch: both modes must accept it.
f4 = torch.empty(1024 * 256 + 16, dtype=torch.float4_e2m1fn_x2, device="cuda")
run([f4.as_strided([1024, 128], [256, 1]), f4.as_strided([1024, 64], [0, 1])],
    -1, expected, kernel="vector")
storage = torch.arange(16384, dtype=torch.float32, device="cuda").to(torch.bfloat16)
run([storage.as_strided([64, 64], [129, 1]), storage[8192:12288].view(64, 64)], -1, expected, kernel="generic")  # inputs share storage (read-only, ok)
big = torch.arange(64 * 448, dtype=torch.float32, device="cuda").to(torch.bfloat16)
run([big.as_strided([64, 128], [200, 1]), big[64 * 128:64 * 224].view(64, 96)], -1, False,
    out=big[64 * 224:].view(64, 224))  # out aliases input storage
print("ROUTING_PASS")
'''.replace("EXPECTED_FAST", repr(not (disabled or host_register)))
        env = os.environ.copy()
        env[DISABLE_OPT] = "1" if disabled else "0"
        env["PYTORCH_CUDA_ALLOC_CONF"] = f"pinned_use_cuda_host_register:{host_register}"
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