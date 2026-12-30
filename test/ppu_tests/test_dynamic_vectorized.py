from math import inf, nan

import torch
from torch.testing._internal.common_device_type import (
    instantiate_device_type_tests,
    largeTensorTest,
)
from torch.testing._internal.common_utils import parametrize, run_tests, TestCase


class TestPPUDynamicVectorized(TestCase):
    @parametrize(
        "op,dtype,layout",
        (
            (torch.add, torch.bfloat16, "aligned"),
            (torch.mul, torch.float32, "aligned"),
            (torch.sub, torch.float16, "aligned"),
            (torch.lt, torch.float32, "mixed_width"),
            (torch.neg, torch.float64, "aligned"),
            (torch.add, torch.bfloat16, "inplace"),
            (torch.add, torch.bfloat16, "unaligned"),
            (torch.add, torch.bfloat16, "tail"),
            (torch.add, torch.bfloat16, "cast"),
        ),
        name_fn=lambda op, dtype, layout: (
            f"{op.__name__}_{str(dtype).removeprefix('torch.')}_{layout}"
        ),
    )
    @largeTensorTest("20GB")
    def test_ppu_dynamic_vectorized(self, device, op, dtype, layout):
        if (
            not getattr(torch.version, "ppu", None)
            or torch.cuda.get_device_capability(device) not in {(8, 9), (9, 0)}
        ):
            self.skipTest("Requires the PPU 890 or 900 architecture")

        itemsize = torch.empty((), dtype=dtype).element_size()
        n = (4 << 30) // itemsize
        size = n + (layout == "tail")
        with torch.cuda.stream(torch.cuda.Stream(device=device)):
            a = torch.empty(
                size + (layout == "unaligned"), device=device, dtype=dtype
            )[-size:]
            b = None if op is torch.neg else torch.empty_like(a)
            out_dtype = (
                torch.bool
                if op is torch.lt
                else torch.float32 if layout == "cast" else dtype
            )
            out = a if layout == "inplace" else torch.empty_like(a, dtype=out_dtype)
            if layout != "inplace":
                out.fill_(True if out_dtype == torch.bool else float("nan"))
            lanes = torch.arange(16, device=device, dtype=dtype)
            tiny = torch.finfo(dtype).tiny
            edge_a = torch.tensor(
                [-0.0, 0.0, nan, -nan, inf, -inf, tiny / 2, -tiny / 2],
                device=device,
                dtype=dtype,
            )
            edge_b = torch.tensor(
                [-0.0, -0.0, 1.0, nan, -inf, inf, tiny / 2, 0.0],
                device=device,
                dtype=dtype,
            )
            edge_a.view(torch.uint8)[2 * itemsize] ^= 1
            refs = []
            for i in range(4):
                left = lanes + 16 * i
                left[: edge_a.numel()].copy_(edge_a)
                a[:n].view(4, -1, 16)[i].copy_(left)
                if b is None:
                    args = (left,)
                else:
                    right = 20 - lanes * 2 + 8 * i
                    right[: edge_b.numel()].copy_(edge_b)
                    b[:n].view(4, -1, 16)[i].copy_(right)
                    args = (left, right)
                # Full legacy vectorized CTAs, well below the dynamic threshold.
                ref = torch.empty(65536, device=device, dtype=out_dtype)
                op(*(arg.repeat(4096) for arg in args), out=ref)
                refs.append(ref[:16].view(torch.uint8))
            if layout == "tail":
                a[-1] = -9
                b[-1] = 12

            args = (a,) if b is None else (a, b)
            op(*args, out=out)
            for region, ref in zip(out[:n].view(4, -1, 16), refs):
                same_bits = (region.view(torch.uint8) == ref).all().item()
                self.assertTrue(same_bits)
            if layout == "tail":
                self.assertEqual(out[-1].item(), 3)


instantiate_device_type_tests(TestPPUDynamicVectorized, globals(), only_for="cuda")

if __name__ == "__main__":
    run_tests()
