import math
import os
import subprocess
import sys
from types import SimpleNamespace
from unittest import SkipTest, mock

import torch
from torch.testing._internal.common_device_type import (
    instantiate_device_type_tests,
    onlyCUDA,
)
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    TestCase,
)


DISABLE_OPT = "PYTORCH_DISABLE_PPU_CHUNK_CAT_OPT"
INPUT_DTYPES = [torch.bfloat16, torch.float16, torch.float32]


def _ppu_opt_capability(cap):
    # Keep in sync with the device gate in try_launch_chunk_cat_opt.
    return cap in ((8, 9), (9, 0))


def chunk_cat_reference(tensors, dim, num_chunks, dtype):
    dim = dim % tensors[0].ndim
    pieces = []
    for tensor in tensors:
        rows = (tensor.size(dim) + num_chunks - 1) // num_chunks
        shape = list(tensor.shape)
        shape[dim] = rows * num_chunks
        padded = torch.zeros(shape, dtype=dtype, device="cpu")
        padded.narrow(dim, 0, tensor.size(dim)).copy_(tensor.cpu())
        pieces.append(padded.reshape(*shape[:dim], num_chunks, -1))
    return torch.cat(pieces, dim=dim + 1)


class TestChunkCat(TestCase):
    def check_chunk_cat(self, tensors, dim, chunks, out):
        expected = chunk_cat_reference(tensors, dim, chunks, out.dtype)
        result = torch.ops.aten._chunk_cat.out(tensors, dim, chunks, out=out)
        self.assertIs(result, out)
        self.assertEqual(out, expected.to(out.device), atol=0, rtol=0)
        return expected

    def inputs(self, shapes, device, offset=0, dtype=torch.bfloat16):
        tensors = []
        for i, shape in enumerate(shapes):
            count = math.prod(shape)
            storage = torch.arange(count + offset, dtype=torch.float32)
            storage = (storage.remainder(251) - 125 + i).to(dtype).to(device)
            tensors.append(storage[offset:].reshape(shape))
        return tensors

    @parametrize("dtype", INPUT_DTYPES)
    @parametrize("chunks", [1, 2, 4, 8])
    def test_mixed_shapes(self, device, chunks, dtype):
        tensors = self.inputs(
            [(128, 64), (64, 128), (12,), (16,), (128,), (9, 1, 4)],
            device, dtype=dtype,
        )
        out = torch.empty(0, dtype=torch.float32, device=device)
        self.check_chunk_cat(tensors, 0, chunks, out)

    @parametrize("dtype", INPUT_DTYPES)
    @parametrize("shape", [(1,), (7,), (8,), (9,), (1023,), (1024,), (1025,), (1033, 7)])
    @parametrize("chunks", [1, 2, 10])
    @parametrize("input_offset", [0, 1, 4])
    @parametrize("output_offset", [0, 1])
    def test_alignment_tail_padding(
        self, device, shape, chunks, input_offset, output_offset, dtype
    ):
        tensors = self.inputs([shape, (3,)], device, offset=input_offset, dtype=dtype)
        expected = chunk_cat_reference(tensors, 0, chunks, torch.float32)
        storage = torch.full(
            (expected.numel() + output_offset + 8,), -42.0, device=device
        )
        out = storage[output_offset:output_offset + expected.numel()].view(expected.shape)
        self.check_chunk_cat(tensors, 0, chunks, out)
        self.assertEqual(
            storage[:output_offset], torch.full_like(storage[:output_offset], -42)
        )
        self.assertEqual(storage[-8:], torch.full_like(storage[-8:], -42))

    @parametrize("dtype", INPUT_DTYPES)
    @parametrize("dim", [0, 1, -1, -2])
    def test_dimensions(self, device, dim, dtype):
        tensors = self.inputs([(3, 11), (3, 7)], device, dtype=dtype)
        if dim in (0, -2):
            tensors[1] = self.inputs([(5, 7)], device, dtype=dtype)[0]
        self.check_chunk_cat(
            tensors, dim, 4, torch.empty(0, dtype=torch.float32, device=device)
        )

    @parametrize("dtype", INPUT_DTYPES)
    @parametrize("layout", ["strided_input", "expanded_input", "strided_output"])
    def test_layout_fallback(self, device, layout, dtype):
        tensors = self.inputs([(33, 16), (12,)], device, dtype=dtype)
        if layout == "strided_input":
            tensors[0] = tensors[0][:, ::2]
        elif layout == "expanded_input":
            tensors[0] = tensors[0][:1].expand(33, 16)
        expected = chunk_cat_reference(tensors, 0, 4, torch.float32)
        if layout == "strided_output":
            storage = torch.full(
                (expected.shape[0], expected.shape[1] * 2), -42.0, device=device
            )
            out = storage[:, ::2]
        else:
            out = torch.empty_like(expected, device=device)
        self.check_chunk_cat(tensors, 0, 4, out)
        if layout == "strided_output":
            self.assertEqual(storage[:, 1::2], torch.full_like(storage[:, 1::2], -42))

    @parametrize("input_dtype", INPUT_DTYPES + [torch.float64, torch.int32])
    @parametrize("output_dtype", [torch.float32, torch.bfloat16, torch.float16])
    def test_dtype_fallback(self, device, input_dtype, output_dtype):
        tensors = self.inputs([(17, 16), (7,)], device, dtype=input_dtype)
        self.check_chunk_cat(
            tensors, 0, 4, torch.empty(0, dtype=output_dtype, device=device)
        )

    def test_all_bfloat16_bits(self, device):
        bits = torch.arange(65536, dtype=torch.int32).to(torch.int16)
        tensor = bits.view(torch.bfloat16).to(device)
        out = torch.empty((1, 65536), dtype=torch.float32, device=device)
        torch.ops.aten._chunk_cat.out([tensor], 0, 1, out=out)
        expected = tensor.float()
        finite = ~torch.isnan(expected)
        self.assertEqual(out.view(-1)[finite], expected[finite], atol=0, rtol=0)
        self.assertEqual(
            out.view(-1)[finite].view(torch.int32), expected[finite].view(torch.int32)
        )
        self.assertEqual(torch.isnan(out.view(-1)), torch.isnan(expected))

    @onlyCUDA
    @parametrize("chunks", [1, 3])
    @parametrize("input_offset", [0, 1, 4])
    @parametrize("output_offset", [0, 1])
    def test_bfloat16_bit_identity(self, device, chunks, input_offset, output_offset):
        bits = torch.arange(65536, dtype=torch.int32)
        storage = torch.zeros(65536 + input_offset, dtype=torch.int16)
        storage[input_offset:].copy_(bits.to(torch.int16))
        tensor = storage.to(device)[input_offset:].view(torch.bfloat16)
        expected = chunk_cat_reference([bits << 16], 0, chunks, torch.int32)
        output_storage = torch.full(
            (expected.numel() + output_offset + 8,), -42.0, device=device
        )
        out = output_storage[
            output_offset:output_offset + expected.numel()
        ].view(expected.shape)
        result = torch.ops.aten._chunk_cat.out([tensor], 0, chunks, out=out)
        self.assertIs(result, out)
        # PPU bf16->fp32 conversion canonicalizes NaN payloads to 0x7FFFFFFF,
        # so only finite values are bit-exact; NaN presence must still match.
        expected = expected.to(device)
        finite = ~torch.isnan(expected.view(torch.float32))
        self.assertEqual(
            out.view(torch.int32)[finite], expected.view(torch.int32)[finite]
        )
        self.assertEqual(
            torch.isnan(out), torch.isnan(expected.view(torch.float32))
        )
        self.assertEqual(
            output_storage[:output_offset],
            torch.full_like(output_storage[:output_offset], -42),
        )
        self.assertEqual(output_storage[-8:], torch.full_like(output_storage[-8:], -42))
        self.assertEqual(tensor.view(torch.int16).cpu(), bits.to(torch.int16))

    @onlyCUDA
    @parametrize("chunks", [1, 3])
    @parametrize("input_offset", [0, 1, 4])
    @parametrize("output_offset", [0, 1])
    def test_all_half_bits(self, device, chunks, input_offset, output_offset):
        bits = torch.arange(65536, dtype=torch.int32).to(torch.int16)
        storage = torch.zeros(65536 + input_offset, dtype=torch.int16)
        storage[input_offset:].copy_(bits)
        tensor = storage.to(device)[input_offset:].view(torch.float16)
        # GPU.float() defines CUDA Half conversion, including NaN payload/sign.
        reference_bits = tensor.float().view(torch.int32)
        expected = chunk_cat_reference([reference_bits], 0, chunks, torch.int32)
        output_storage = torch.full(
            (expected.numel() + output_offset + 8,), -42.0, device=device
        )
        out = output_storage[
            output_offset:output_offset + expected.numel()
        ].view(expected.shape)
        result = torch.ops.aten._chunk_cat.out([tensor], 0, chunks, out=out)
        self.assertIs(result, out)
        self.assertEqual(out.view(torch.int32), expected.to(device))
        self.assertEqual(
            output_storage[:output_offset],
            torch.full_like(output_storage[:output_offset], -42),
        )
        self.assertEqual(output_storage[-8:], torch.full_like(output_storage[-8:], -42))
        self.assertEqual(tensor.view(torch.int16).cpu(), bits)

    @onlyCUDA
    @parametrize("chunks", [1, 3, 10])
    @parametrize("input_offset", [0, 1, 4])
    @parametrize("output_offset", [0, 1])
    def test_float32_bit_identity(self, device, chunks, input_offset, output_offset):
        special = torch.tensor(
            [
                0x00000000, 0x80000000, 0x7F800000, 0xFF800000,
                0x7FC00000, 0xFFC00000, 0x7FC12345, 0xFFC54321,
                0x7F800001, 0xFF800001, 0x7FA12345, 0xFFA54321,
                0x00000001, 0x80000001, 0x007FFFFF, 0x807FFFFF,
                0x00800000, 0x80800000, 0x7F7FFFFF, 0xFF7FFFFF,
                0x3F800000, 0xBF800000,
            ], dtype=torch.int64,
        )
        random_bits = torch.randint(
            0, 1 << 32, (65536,), dtype=torch.int64,
            generator=torch.Generator().manual_seed(195),
        )
        bit_inputs = [
            torch.cat([special, random_bits, special.flip(0)]).to(torch.int32),
            special.repeat(3)[:63].to(torch.int32).reshape(9, 7),
        ]
        tensors = []
        for bits in bit_inputs:
            storage = torch.full(
                (bits.numel() + input_offset + 8,), 0x7FC12345, dtype=torch.int32
            )
            storage[input_offset:input_offset + bits.numel()].copy_(bits.view(-1))
            tensors.append(
                storage.to(device)[input_offset:input_offset + bits.numel()]
                .view(torch.float32).reshape(bits.shape)
            )
        expected = chunk_cat_reference(bit_inputs, 0, chunks, torch.int32)
        output_storage = torch.full(
            (expected.numel() + output_offset + 8,), -42.0, device=device
        )
        out = output_storage[
            output_offset:output_offset + expected.numel()
        ].view(expected.shape)
        result = torch.ops.aten._chunk_cat.out(tensors, 0, chunks, out=out)
        self.assertIs(result, out)
        self.assertEqual(out.view(torch.int32), expected.to(device))
        self.assertEqual(
            output_storage[:output_offset],
            torch.full_like(output_storage[:output_offset], -42),
        )
        self.assertEqual(output_storage[-8:], torch.full_like(output_storage[-8:], -42))
        for tensor, bits in zip(tensors, bit_inputs):
            self.assertEqual(tensor.view(torch.int32).cpu(), bits)

    @onlyCUDA
    @parametrize("dtype", INPUT_DTYPES)
    def test_nondefault_stream(self, device, dtype):
        tensors = self.inputs([(1025, 16), (12,)], device, dtype=dtype)
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        out = torch.empty(0, dtype=torch.float32, device=device)
        with torch.cuda.stream(stream):
            for i in range(8):
                for tensor in tensors:
                    tensor.fill_(i)
                torch.ops.aten._chunk_cat.out(tensors, 0, 4, out=out)
        stream.synchronize()
        expected = chunk_cat_reference(tensors, 0, 4, out.dtype)
        self.assertEqual(out, expected.to(device), atol=0, rtol=0)

    @parametrize("alias", ["same_region", "disjoint_shared_storage"])
    def test_alias_fallback(self, device, alias):
        storage = torch.arange(8192, dtype=torch.float32, device=device)
        tensor = storage[:4096]
        out = (tensor if alias == "same_region" else storage[4096:]).view(4, 1024)
        if torch.device(device).type == "cpu" and alias == "same_region":
            with self.assertRaisesRegex(RuntimeError, "refer to a single memory location"):
                torch.ops.aten._chunk_cat.out([tensor], 0, 4, out=out)
        else:
            self.check_chunk_cat([tensor], 0, 4, out)

    @parametrize("invalid", ["empty_list", "empty_tensor", "chunks", "mixed_dtype"])
    def test_validation(self, device, invalid):
        tensors = self.inputs([(8,)], device)
        chunks = 2
        if invalid == "empty_list":
            tensors = []
        elif invalid == "empty_tensor":
            tensors = [torch.empty(0, dtype=torch.bfloat16, device=device)]
        elif invalid == "chunks":
            chunks = 0
        else:
            tensors.append(tensors[0].float())
        expected_messages = {
            "empty_list": "_chunk_cat expects a non-empty input tensor list",
            "empty_tensor": "_chunk_cat expects non-empty tensor",
            "chunks": "_chunk_cat expects positive num_chunks",
            "mixed_dtype": "_chunk_cat expects all input tensors with the same dtype",
        }
        out = torch.empty(0, device=device)
        with self.assertRaisesRegex(RuntimeError, expected_messages[invalid]):
            torch.ops.aten._chunk_cat.out(tensors, 0, chunks, out=out)

    @parametrize("pair", [(torch.bfloat16, torch.float16), (torch.float16, torch.float32)])
    def test_uniform_dtype_validation(self, device, pair):
        tensors = [self.inputs([(8,)], device, dtype=dtype)[0] for dtype in pair]
        with self.assertRaisesRegex(
            RuntimeError, "_chunk_cat expects all input tensors with the same dtype"
        ):
            torch.ops.aten._chunk_cat.out(
                tensors, 0, 4, out=torch.empty(0, dtype=torch.float32, device=device)
            )

    @onlyCUDA
    @parametrize("disabled", [False, True])
    def test_routing(self, device, disabled):
        if not getattr(torch.version, "ppu", None):
            self.skipTest("requires a USE_PPU build")
        prop = torch.cuda.get_device_properties(device)
        if not _ppu_opt_capability((prop.major, prop.minor)):
            self.skipTest("requires PPU 890 or 900")
        if (
            torch.profiler.ProfilerActivity.CUDA
            not in torch.profiler.supported_activities()
        ):
            self.skipTest("requires CUDA kernel tracing")
        script = r'''
import torch
fast = "ppu_chunk_cat_float_vector_kernel"
def run(inputs, dim, out, expected_fast):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as p:
        torch.ops.aten._chunk_cat.out(inputs, dim, 4, out=out)
        torch.cuda.synchronize()
    hit = any(fast in e.name for e in p.events())
    assert hit == expected_fast, (hit, expected_fast, [e.name for e in p.events()])
expected = EXPECTED_FAST
for dtype in (torch.bfloat16, torch.float16, torch.float32):
    x = torch.arange(1025 * 16, device="cuda", dtype=torch.float32).to(dtype).view(1025, 16)
    y = torch.ones(12, device="cuda", dtype=dtype)
    run([x, y], 0, torch.empty(0, device="cuda"), expected)
    run([x.view(-1)[1:], y], 0, torch.empty(0, device="cuda"), expected)
    run([x], -2, torch.empty(0, device="cuda"), expected)
    run([x[:, ::2], y], 0, torch.empty(0, device="cuda"), False)
    run([x[:1].expand(1025, 16), y], 0, torch.empty(0, device="cuda"), False)
    run([x], 1, torch.empty(0, device="cuda"), False)
    for output_dtype in (torch.bfloat16, torch.float16, torch.float64):
        run([x], 0, torch.empty(0, device="cuda", dtype=output_dtype), False)
    run([x, y], 0, torch.empty((4, 8230), device="cuda")[:, ::2], False)
for dtype in (torch.float64, torch.int32):
    run([torch.ones(33, device="cuda", dtype=dtype)], 0, torch.empty(0, device="cuda"), False)
storage = torch.arange(8192, dtype=torch.float32, device="cuda")
run([storage[:4096]], 0, storage[:4096].view(4, 1024), False)
run([storage[:4096]], 0, storage[4096:].view(4, 1024), False)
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


ROUTING_TEST = TestChunkCat.test_routing.__wrapped__


class TestChunkCatProfilerSupport(TestCase):
    @parametrize("disabled", [False, True])
    @parametrize("tracing", ["empty", "cpu_only"])
    def test_requires_cuda_tracing(self, disabled, tracing):
        activities = set()
        if tracing == "cpu_only":
            activities.add(torch.profiler.ProfilerActivity.CPU)
        with (
            mock.patch.object(torch.version, "ppu", "test", create=True),
            mock.patch.object(
                torch.cuda,
                "get_device_properties",
                return_value=SimpleNamespace(major=8, minor=9),
            ),
            mock.patch.object(
                torch.profiler, "supported_activities", return_value=activities
            ),
            mock.patch.object(subprocess, "run") as run,
        ):
            with self.assertRaisesRegex(SkipTest, "requires CUDA kernel tracing"):
                ROUTING_TEST(self, "cuda:0", disabled)
            run.assert_not_called()


instantiate_parametrized_tests(TestChunkCatProfilerSupport)
instantiate_device_type_tests(TestChunkCat, globals())

if __name__ == "__main__":
    run_tests()
