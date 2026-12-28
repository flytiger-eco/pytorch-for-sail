import torch
from torch.testing._internal.common_device_type import (
    instantiate_device_type_tests,
    onlyCUDA,
)
from torch.testing._internal.common_utils import parametrize, run_tests, TestCase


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
        if torch.profiler.ProfilerActivity.CUDA not in torch.profiler.supported_activities():
            self.skipTest("requires CUDA kernel tracing")

        tail = {"tail_1": 1, "tail_1023": 1023, "small": -1}.get(case, 0)
        n = 8 * 1024 * 1024 + tail
        src_offset = {"vector_aligned_offsets": 4, "misaligned_input": 1}.get(case, 0)
        dst_offset = {"vector_aligned_offsets": 4, "misaligned_output": 1}.get(case, 0)
        src_stride = 2 if case == "strided" else 1
        fast = case not in ("misaligned_input", "misaligned_output", "strided", "small")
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

        torch.cuda.synchronize(device)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as p:
            dst.copy_(src)
            torch.cuda.synchronize(device)
        names = [e.name for e in p.events()]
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
        self.assertEqual(dst_storage[:dst_offset], torch.full_like(dst_storage[:dst_offset], -17))
        self.assertEqual(dst_storage[-8:], torch.full_like(dst_storage[-8:], -17))


instantiate_device_type_tests(TestBFloat16Copy, globals(), only_for="cuda")

if __name__ == "__main__":
    run_tests()
