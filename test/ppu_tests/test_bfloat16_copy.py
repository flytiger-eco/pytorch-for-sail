import math
import os

import torch
from torch.autograd import DeviceType
from torch.testing._internal.common_device_type import (
    instantiate_device_type_tests,
    largeTensorTest,
    onlyCUDA,
)
from torch.testing._internal.common_utils import parametrize, run_tests, TestCase


PPU_COPY_OPT_ENABLED = os.environ.get("PYTORCH_ENABLE_PPU_ELEMENTWISE_OPT") == "1"


def _copy_and_get_kernel_names(dst, src, device):
    activity = torch.profiler.ProfilerActivity.CUDA
    if activity not in torch.profiler.supported_activities():
        dst.copy_(src)
        return None

    torch.cuda.synchronize(device)
    with torch.profiler.profile(activities=[activity]) as profile:
        dst.copy_(src)
        torch.cuda.synchronize(device)
    return [
        event.name for event in profile.events() if event.device_type == DeviceType.CUDA
    ]


class TestBFloat16Copy(TestCase):
    @onlyCUDA
    @parametrize(
        "case",
        [
            "aligned",
            "vector_aligned_offsets",
            "tail_1",
            "tail_1023",
            "transposed",
            "misaligned_input",
            "misaligned_output",
            "strided",
            "small",
        ],
    )
    def test_fp32_to_bf16_copy(self, device, case):
        if not getattr(torch.version, "ppu", None):
            self.skipTest("requires a PPU build")
        prop = torch.cuda.get_device_properties(device)
        if (prop.major, prop.minor) not in ((8, 9), (9, 0)):
            self.skipTest("requires PPU 890 or 900")

        tail = {"tail_1": 1, "tail_1023": 1023, "small": -1}.get(case, 0)
        n = 8 * 1024 * 1024 + tail
        src_offset = {"vector_aligned_offsets": 4, "misaligned_input": 1}.get(case, 0)
        dst_offset = {"vector_aligned_offsets": 4, "misaligned_output": 1}.get(case, 0)
        src_stride = 2 if case == "strided" else 1
        fast = PPU_COPY_OPT_ENABLED and case not in (
            "misaligned_input", "misaligned_output", "strided", "small"
        )
        src_storage = torch.empty(src_offset + src_stride * n).uniform_(-16, 16)
        cpu_src = src_storage[src_offset::src_stride]
        special = torch.tensor(
            [
                0.0,
                -0.0,
                1.00390625,
                1.01171875,
                -1.00390625,
                float("inf"),
                -float("inf"),
                float("nan"),
            ]
        )
        cpu_src[: special.numel()] = special
        cpu_src[-special.numel() :] = special
        src = src_storage.to(device)[src_offset::src_stride]
        dst_storage = torch.full(
            (dst_offset + n + 8,), -17, device=device, dtype=torch.bfloat16
        )
        dst = dst_storage[dst_offset : dst_offset + n]
        if case == "transposed":
            src = src.view(-1, 512).t()
            dst = dst.view(-1, 512).t()
            cpu_src = cpu_src.view(-1, 512).t()

        names = _copy_and_get_kernel_names(dst, src, device)
        if names is not None:
            self.assertEqual(
                sum("ppu_fp32_to_bf16_striped_kernel" in name for name in names),
                int(fast),
                msg=str(names),
            )
            self.assertEqual(
                sum("bfloat16_copy_kernel_cuda" in name for name in names),
                int(not fast),
                msg=str(names),
            )
        actual = dst.cpu()
        expected = cpu_src.to(torch.bfloat16)
        self.assertEqual(actual, expected, atol=0, rtol=0)
        zeros = expected == 0
        self.assertEqual(actual[zeros].signbit(), expected[zeros].signbit())
        prefix = dst_storage[:dst_offset]
        self.assertEqual(prefix, torch.full_like(prefix, -17))
        self.assertEqual(dst_storage[-8:], torch.full_like(dst_storage[-8:], -17))

    @onlyCUDA
    @largeTensorTest("4GB")
    @parametrize(
        "case",
        ("below_limit", "at_limit", "one_element_tail", "misaligned_src", "misaligned_dst"),
    )
    def test_large_fp32_to_bf16_copy(self, device, case):
        if not getattr(torch.version, "ppu", None):
            self.skipTest("requires a PPU build")
        prop = torch.cuda.get_device_properties(device)
        if (prop.major, prop.minor) not in ((8, 9), (9, 0)):
            self.skipTest("requires PPU 890 or 900")

        limit = 2**29
        n = limit + {"below_limit": -1, "at_limit": 0}.get(case, 1)
        src_offset = int(case == "misaligned_src")
        dst_offset = int(case == "misaligned_dst")
        src = torch.full((n + src_offset,), 3.75, device=device, dtype=torch.float32)
        src = src[src_offset:]
        dst_storage = torch.full(
            (n + dst_offset + 8,), -17, device=device, dtype=torch.bfloat16
        )
        dst = dst_storage[dst_offset : dst_offset + n]
        positions = (0, n // 2 - 8, limit // 2 + 1024 - 8, n - 16)
        for i, start in enumerate(positions):
            src[start : start + 16].copy_(
                torch.linspace(-i - 0.3, i + 0.5, 16, device=device)
            )

        names = _copy_and_get_kernel_names(dst, src, device)
        if names is not None:
            fast = PPU_COPY_OPT_ENABLED and not (src_offset or dst_offset)
            launches = 1 + int(n > limit)
            self.assertEqual(
                sum("ppu_fp32_to_bf16_striped_kernel" in name for name in names),
                launches if fast else 0,
                msg=str(names),
            )
            self.assertEqual(
                sum("bfloat16_copy_kernel_cuda" in name for name in names),
                0 if fast else launches,
                msg=str(names),
            )
        for start in positions:
            expected = src[start : start + 16].cpu().to(torch.bfloat16)
            actual = dst[start : start + 16].cpu()
            self.assertEqual(actual.view(torch.int16), expected.view(torch.int16))
        prefix = dst_storage[:dst_offset]
        self.assertEqual(prefix, torch.full_like(prefix, -17))
        self.assertEqual(dst_storage[-8:], torch.full_like(dst_storage[-8:], -17))


class TestUint8Copy(TestCase):
    @onlyCUDA
    @parametrize(
        "case",
        (
            "vec4",
            "vec4_multiword",
            "vec4_misaligned_src",
            "vec4_misaligned_dst",
            "vec4_below_threshold",
            "tiled",
            "tiled_misaligned_src",
            "tiled_misaligned_dst",
            "tiled_incomplete_tile",
        ),
    )
    def test_uint8_strided_copy(self, device, case):
        if not getattr(torch.version, "ppu", None):
            self.skipTest("requires a PPU build")
        if torch.cuda.get_device_capability(device) != (9, 0):
            self.skipTest("requires PPU 900")

        if case.startswith("tiled"):
            a = 45 if case == "tiled_incomplete_tile" else 44
            shape = (a, 101, 32, 4, 4)
            src_strides = (128, 512 * a, 1, 32, 128 * a)
        else:
            if case == "vec4_multiword":
                shape = (257, 513, 16)
            elif case == "vec4_below_threshold":
                shape = (512, 1023, 4)
            else:
                shape = (513, 1023, 4)
            rows, _, width = shape
            src_strides = (width, rows * width, 1)

        src_offset = 4 + int(case.endswith("misaligned_src"))
        dst_offset = 12 + int(case.endswith("misaligned_dst"))
        n = math.prod(shape)
        cpu_storage = torch.randint(
            0,
            256,
            (src_offset + n,),
            dtype=torch.uint8,
            generator=torch.Generator().manual_seed(0),
        )
        expected = cpu_storage.as_strided(shape, src_strides, src_offset)
        src = cpu_storage.to(device).as_strided(shape, src_strides, src_offset)
        canary = 0xA5
        dst_storage = torch.full(
            (dst_offset + n + 16,), canary, device=device, dtype=torch.uint8
        )
        dst = dst_storage[dst_offset : dst_offset + n].view(shape)

        names = _copy_and_get_kernel_names(dst, src, device)
        if names is not None:
            kernels = {
                "vec4": "ppu_uint8_copy_vec4_kernel",
                "tiled": "ppu_uint8_copy_tiled_reorder_kernel",
                "native": "direct_copy_kernel_cuda",
            }
            route = "native"
            if PPU_COPY_OPT_ENABLED:
                route = {
                    "vec4": "vec4",
                    "vec4_multiword": "vec4",
                    "tiled": "tiled",
                }.get(case, "native")
            for key, kernel in kernels.items():
                self.assertEqual(
                    sum(kernel in name for name in names),
                    int(key == route),
                    msg=str(names),
                )

        self.assertEqual(dst.cpu(), expected, atol=0, rtol=0)
        prefix = dst_storage[:dst_offset]
        suffix = dst_storage[dst_offset + n :]
        self.assertEqual(prefix, torch.full_like(prefix, canary))
        self.assertEqual(suffix, torch.full_like(suffix, canary))


instantiate_device_type_tests(TestBFloat16Copy, globals(), only_for="cuda")
instantiate_device_type_tests(TestUint8Copy, globals(), only_for="cuda")

if __name__ == "__main__":
    run_tests()
