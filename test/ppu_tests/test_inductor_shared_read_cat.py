# Owner(s): ["module: inductor"]
import builtins
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch._inductor.config as config
from torch._inductor import lowering, metrics
from torch._inductor.test_case import TestCase as InductorTestCase
from torch._inductor.utils import is_ppu_sm89, run_and_get_code
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import instantiate_parametrized_tests, parametrize
from torch.testing._internal.inductor_utils import GPU_TYPE, HAS_GPU_AND_TRITON
from torch.testing._internal.triton_utils import requires_gpu_and_triton


aten = torch.ops.aten
DEVICE = GPU_TYPE


def T(*size, dtype=torch.float32, device=DEVICE, grad=False):
    return torch.randn(size, dtype=dtype, device=device, requires_grad=grad)


class TestCase(InductorTestCase):
    device = DEVICE

    def setUp(self):
        super().setUp()
        if not HAS_GPU_AND_TRITON or not is_ppu_sm89(torch.device(DEVICE)):
            self.skipTest("Shared-read cat optimization requires PPU SM89")
        from torch._inductor import ppu_shared_read_cat

        self.shared_read_cat = ppu_shared_read_cat


class SharedReadCatTests(TestCase):
    def compile_cat(self, fn, args, *, force_pointwise=False, dynamic=False):
        torch._dynamo.reset()
        metrics.reset()
        with config.patch(force_pointwise_cat=force_pointwise, fx_graph_cache=False):
            result, code = run_and_get_code(
                torch.compile(fn, fullgraph=True, dynamic=dynamic), *args
            )
        return result, "\n".join(code), metrics.generated_kernel_count

    @requires_gpu_and_triton
    def test_shared_reads(self):
        for shape, dim in [
            ((257,), 0),
            ((17, 33), 0),
            ((17, 33), -1),
            ((3, 1, 65), -1),
        ]:
            with self.subTest(shape=shape, dim=dim):

                def fn(x, y):
                    s = x.sigmoid()
                    return torch.cat((s * y, s + x), dim)

                args = (T(*shape), T(*shape))
                result, code, kernels = self.compile_cat(fn, args)
                self.assertEqual(result, fn(*args))
                self.assertEqual(kernels, 1)
                self.assertEqual(code.count("tl.load("), 2)
                self.assertEqual(code.count("tl.store("), 2)
                self.assertEqual(code.count("tl.sigmoid("), 1)
                reference, old_code, old_kernels = self.compile_cat(
                    fn, args, force_pointwise=True
                )
                self.assertEqual(result, reference, atol=0, rtol=0)
                self.assertEqual(old_kernels, 1)
                self.assertEqual(old_code.count("tl.store("), 1)

    @requires_gpu_and_triton
    def test_fallbacks(self):
        x, y, b = T(17, 33), T(17, 33), T(33)

        def multi_user(x):
            a = x.sin()
            return torch.cat((a, x.cos()), -1), a

        cases = [
            (
                "different_inputs",
                lambda x, y: torch.cat((x.sin(), y.cos()), -1),
                (x, y),
                False,
            ),
            (
                "different_offsets",
                lambda x: torch.cat((x[:, :16].sin(), x[:, 16:32].cos()), -1),
                (x,),
                False,
            ),
            (
                "different_shapes",
                lambda x: torch.cat((x[:, :16].sin(), x[:, 16:].cos()), -1),
                (x,),
                False,
            ),
            (
                "different_indices",
                lambda x: torch.cat((x.sin(), x.t().cos()), -1),
                (T(17, 17),),
                False,
            ),
            (
                "downstream",
                lambda x: torch.cat((x.sin(), x.cos()), -1).cos(),
                (x,),
                False,
            ),
            ("multiple_users", multi_user, (x,), False),
            (
                "broadcast_only",
                lambda x, y, b: torch.cat((x + b, y * b), -1),
                (x, y, b),
                False,
            ),
            (
                "reduction",
                lambda x: torch.cat((x.sum(-1).sin(), x.sum(-1).cos()), -1),
                (x,),
                False,
            ),
            (
                "realized_input",
                lambda x: torch.cat((x, x.cos()), -1),
                (x,),
                False,
            ),
            (
                "integer_conversion",
                lambda x: torch.cat((x.sin(), x.cos()), -1).to(torch.int32),
                (x,),
                False,
            ),
            (
                "conversion_downstream",
                lambda x: torch.cat((x.sin(), x.cos()), -1)
                .to(torch.float16)
                .cos(),
                (x,),
                False,
            ),
            (
                "cat_multiple_users",
                lambda x: (
                    (z := torch.cat((x.sin(), x.cos()), -1)),
                    z.to(torch.bfloat16),
                ),
                (x,),
                True,
            ),
        ]
        original = self.shared_read_cat._cat_inputs_share_read
        for name, fn, args, dynamic in cases:
            with self.subTest(name=name):
                decisions = []

                def record(inputs):
                    decision = original(inputs)
                    decisions.append(decision)
                    return decision

                with patch.object(self.shared_read_cat, "_cat_inputs_share_read", record):
                    result, _, _ = self.compile_cat(fn, args, dynamic=dynamic)
                self.assertFalse(any(decisions), decisions)
                self.assertEqual(result, fn(*args))

    def assert_same_bits(self, actual, expected):
        self.assertEqual(actual.dtype, expected.dtype)
        self.assertEqual(actual.shape, expected.shape)
        self.assertEqual(actual.stride(), expected.stride())
        self.assertEqual(torch.isnan(actual), torch.isnan(expected))
        # Compare every byte including NaN signs and payloads; masking NaNs out would
        # let NaN-bit changes pass unnoticed.
        self.assertEqual(
            actual.contiguous().view(torch.uint8),
            expected.contiguous().view(torch.uint8),
        )

    @requires_gpu_and_triton
    def test_dynamic_terminal_cast(self):
        for cast in (False, True):
            with self.subTest(cast=cast):
                torch._dynamo.reset()
                decisions = []
                graphs = []
                original = self.shared_read_cat._cat_inputs_share_read

                def fn(x):
                    s = x.sigmoid()
                    result = torch.cat((s * x, s + x), -1)
                    return result.to(torch.bfloat16) if cast else result

                def record(inputs):
                    decision = original(inputs)
                    decisions.append(decision)
                    return decision

                def backend(gm, inputs):
                    with patch.object(self.shared_read_cat, "_cat_inputs_share_read", record):
                        from torch._inductor.graph import GraphLowering

                        with patch.object(GraphLowering, "save_output_code", graphs.append):
                            return torch._inductor.compile(gm, inputs)

                with config.patch(fx_graph_cache=False):
                    compiled = torch.compile(fn, backend=backend, fullgraph=True, dynamic=True)
                    for shape in ((17, 33), (19, 65), (31, 33)):
                        x = T(*shape)
                        actual = compiled(x)
                        self.assertEqual(actual, fn(x))
                self.assertTrue(decisions)
                self.assertTrue(all(decisions), decisions)
                self.assertTrue(graphs)
                for code in graphs:
                    self.assertEqual(code.count("tl.load("), 1)
                    self.assertEqual(code.count("tl.store("), 2)

    @requires_gpu_and_triton
    def test_terminal_cast_numerics(self):
        def fn(x, target):
            return torch.cat((x * 1.125 + 0.25, x * 0.875 - 0.25), -1).to(target)

        for source in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            for target in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
                with self.subTest(source=source, target=target):
                    x = T(17, 33, dtype=source)
                    x.flatten()[:8] = torch.tensor(
                        [0.0, -0.0, float("inf"), -float("inf"), float("nan"), -80, 80, 1e-7],
                        device=DEVICE,
                        dtype=source,
                    )
                    actual, code, kernels = self.compile_cat(fn, (x, target))
                    with patch.object(self.shared_read_cat, "_cat_inputs_share_read", return_value=False):
                        expected, _, _ = self.compile_cat(fn, (x, target))
                    self.assert_same_bits(actual, expected)
                    self.assertEqual(kernels, 1)
                    self.assertEqual(code.count("tl.store("), 2)

        for source in (torch.float16, torch.bfloat16):
            x = torch.arange(65536, device=DEVICE, dtype=torch.int32).to(torch.int16)
            x = x.view(source).reshape(64, 1024)
            actual, _, _ = self.compile_cat(fn, (x, torch.bfloat16))
            with patch.object(self.shared_read_cat, "_cat_inputs_share_read", return_value=False):
                expected, _, _ = self.compile_cat(fn, (x, torch.bfloat16))
            self.assert_same_bits(actual, expected)

    @requires_gpu_and_triton
    def test_type_promotion_terminal_cast(self):
        def fn(x):
            # Existing rounding on the FP16 branch must precede the FP32 type promotion of cat.
            return torch.cat((x * 1.125 + 0.25, x.float() * 0.875 - 0.25), -1).to(torch.bfloat16)

        x = T(17, 33, dtype=torch.float16)
        actual, code, kernels = self.compile_cat(fn, (x,))
        with patch.object(self.shared_read_cat, "_cat_inputs_share_read", return_value=False):
            expected, _, _ = self.compile_cat(fn, (x,))
        self.assert_same_bits(actual, expected)
        self.assertEqual(kernels, 1)
        self.assertEqual(code.count("tl.store("), 2)

    @requires_gpu_and_triton
    def test_terminal_cast_skips_heuristic_realization(self):
        def fn(g, y):
            a, b = y.chunk(2, -1)
            s = a.sigmoid()
            return torch.cat((g * s * (1 + a * (1 - s)) * b, g * s * a), -1).to(
                torch.bfloat16
            )

        args = (T(17, 33), T(17, 66))
        with config.patch(realize_opcount_threshold=15):
            actual, code, kernels = self.compile_cat(fn, args)
            with patch.object(self.shared_read_cat, "_cat_inputs_share_read", return_value=False):
                expected, _, _ = self.compile_cat(fn, args)
        self.assert_same_bits(actual, expected)
        self.assertEqual(kernels, 1)
        self.assertEqual(code.count("tl.store("), 2)

    @requires_gpu_and_triton
    def test_terminal_cast_independent_reduction(self):
        def fn(x):
            s = x.sigmoid()
            return torch.cat((s * x, s + x), -1).to(torch.bfloat16), (x * x).sum(-1, keepdim=True)

        for dynamic in (False, True):
            for shape in ((17, 33), (1024, 512), (17, 4096)):
                with self.subTest(dynamic=dynamic, shape=shape):
                    x = T(*shape)
                    actual, code, kernels = self.compile_cat(fn, (x,), dynamic=dynamic)
                    with patch.object(self.shared_read_cat, "_cat_inputs_share_read", return_value=False):
                        expected, _, _ = self.compile_cat(fn, (x,), dynamic=dynamic)
                    for a, b in zip(actual, expected):
                        self.assert_same_bits(a, b)
                    # The reduction stays independent: the shared-read cat branch is never fused
                    # with the sibling reduction, so exactly two standard kernels are emitted.
                    self.assertEqual(kernels, 2)
                    self.assertEqual(code.count("tl.sum("), 1)
                    self.assertEqual(code.count("tl.store("), 3)

    @requires_gpu_and_triton
    def test_swiglu_numerics(self):
        def backward(g, y):
            a, b = y.chunk(2, -1)
            return torch.cat(
                (
                    g * a.sigmoid() * (1 + a * (1 - a.sigmoid())) * b,
                    g * torch.nn.functional.silu(a),
                ),
                -1,
            )

        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                x = T(17, 1, 66, dtype=dtype)
                g = T(17, 1, 33, dtype=dtype)
                x.flatten()[:8] = torch.tensor(
                    [0.0, -0.0, float("inf"), -float("inf"), float("nan"), -80, 80, 1e-7],
                    device=DEVICE,
                    dtype=dtype,
                )
                result, code, kernels = self.compile_cat(backward, (g, x))
                reference, _, _ = self.compile_cat(
                    backward, (g, x), force_pointwise=True
                )
                self.assertEqual(kernels, 1)
                self.assertEqual(code.count("tl.load("), 3)
                self.assertEqual(code.count("tl.store("), 2)
                self.assertEqual(torch.isnan(result), torch.isnan(reference))
                bits = torch.int32 if dtype == torch.float32 else torch.int16
                self.assertEqual(result.view(bits), reference.view(bits))

        # Exhaust all BF16 encodings, including subnormals, infinities, NaNs and signed zeros.
        a = torch.arange(65536, device=DEVICE, dtype=torch.int32).to(torch.int16)
        a = a.view(torch.bfloat16).reshape(64, 1, 1024)
        b = T(64, 1, 1024, dtype=torch.bfloat16)
        g = T(64, 1, 1024, dtype=torch.bfloat16)
        args = (g, torch.cat((a, b), -1))
        result, code, kernels = self.compile_cat(backward, args)
        reference, _, _ = self.compile_cat(backward, args, force_pointwise=True)
        self.assertEqual(kernels, 1)
        self.assertEqual(code.count("tl.store("), 2)
        self.assertEqual(torch.isnan(result), torch.isnan(reference))
        self.assertEqual(result.view(torch.int16), reference.view(torch.int16))

    @requires_gpu_and_triton
    def test_autograd(self):
        def fn(x):
            return torch.cat((x.sin(), x.cos()), -1)

        x = T(17, 33, grad=True)
        actual = torch.compile(fn, fullgraph=True)(x)
        expected = fn(x)
        grad = torch.randn_like(expected)
        self.assertEqual(actual, expected)
        self.assertEqual(
            torch.autograd.grad(actual, x, grad),
            torch.autograd.grad(expected, x, grad),
        )


class SharedReadCatGuardTests(TestCase):
    compile_cat = SharedReadCatTests.compile_cat
    assert_same_bits = SharedReadCatTests.assert_same_bits

    @requires_gpu_and_triton
    @parametrize("cast", [False, True])
    @parametrize(
        "setting, value, shape, admitted",
        [
            ("max_fusion_size", 1, (32,), False),
            ("max_fusion_size", 2, (32,), True),
            ("max_fusion_unique_io_buffers", 2, (32,), False),
            ("max_fusion_unique_io_buffers", 3, (32,), True),
            ("score_fusion_memory_threshold", 129, (32,), False),
            ("score_fusion_memory_threshold", 128, (32,), True),
            ("score_fusion_memory_threshold", 0, (2, 1, 3, 5), False),
            ("score_fusion_memory_threshold", 0, (2, 2, 3, 5), True),
        ],
    )
    def test_admission_boundaries(self, device, cast, setting, value, shape, admitted):
        def fn(x):
            result = torch.cat((x + 1, x * 2), 0)
            return result.bfloat16() if cast else result

        args = (T(*shape, device=device),)
        decisions = []
        original = self.shared_read_cat._cat_inputs_share_read

        def record(inputs):
            result = original(inputs)
            decisions.append(result)
            return result

        with config.patch({setting: value}):
            with patch.object(self.shared_read_cat, "_cat_inputs_share_read", record):
                actual, code, kernels = self.compile_cat(fn, args)
            with patch.object(
                self.shared_read_cat, "_cat_inputs_share_read", return_value=False
            ):
                expected, _, _ = self.compile_cat(fn, args)
        self.assertTrue(decisions)
        self.assertEqual(decisions, [admitted] * len(decisions))
        self.assert_same_bits(actual, expected)
        self.assert_same_bits(actual, fn(*args))
        self.assertEqual(kernels, 1)
        self.assertEqual(code.count("tl.store("), 2 if admitted else 1)

    @requires_gpu_and_triton
    @parametrize("width", [1024, 1025, 1057])
    @parametrize("target", [torch.float16, torch.bfloat16, torch.float64])
    @parametrize("padding", [False, True])
    def test_terminal_cast_padding(self, device, width, target, padding):
        def fn(x):
            return torch.cat((x + 1, x * 2), -1).to(target)

        args = (T(17, width, device=device),)
        with config.patch(comprehensive_padding=padding):
            actual, code, kernels = self.compile_cat(fn, args)
            with patch.object(
                self.shared_read_cat, "_cat_inputs_share_read", return_value=False
            ):
                expected, reference_code, reference_kernels = self.compile_cat(fn, args)
        self.assert_same_bits(actual, expected)
        self.assert_same_bits(actual, fn(*args))
        self.assertEqual(actual.stride(), (2 * width, 1))
        self.assertEqual(kernels, 1)
        self.assertEqual(reference_kernels, 1)
        self.assertEqual(code.count("def triton_"), 1)
        self.assertEqual(code.count(".run("), 1)
        self.assertEqual(code.count("empty_strided_cuda("), 1)
        self.assertEqual(reference_code.count("empty_strided_cuda("), 1)
        self.assertEqual(code.count("tl.store("), 2)
        self.assertEqual(reference_code.count("tl.store("), 1)

    @requires_gpu_and_triton
    @parametrize("target", [torch.complex64, torch.complex128])
    def test_complex_fallback(self, device, target):
        def fn(x):
            return torch.cat((x + 1, x * 2), -1).to(target)

        args = (T(17, 33, device=device),)
        actual, _, _ = self.compile_cat(fn, args)
        with patch.object(
            self.shared_read_cat, "_cat_inputs_share_read", return_value=False
        ):
            expected, _, _ = self.compile_cat(fn, args)
        self.assert_same_bits(actual, expected)
        self.assert_same_bits(actual, fn(*args))

    @requires_gpu_and_triton
    @parametrize("shape", [(32, 64, 128), (16, 32, 64)])
    @parametrize("layout", ["mismatched", "matching", "contiguous", "one_permuted"])
    @parametrize("target", [None, torch.float16, torch.bfloat16, torch.float64])
    def test_read_patterns(self, device, shape, layout, target):
        from torch._inductor.graph import GraphLowering

        a, b, c = shape
        y_shape = shape if layout == "contiguous" else (b, c, a)
        z_shape = (
            (b, c, a)
            if layout == "matching"
            else (a, c, b)
            if layout == "mismatched"
            else shape
        )
        args = (
            T(*shape, device=device),
            T(*y_shape, device=device),
            T(*z_shape, device=device),
        )

        def fn(x, y, z):
            y_view = y if layout == "contiguous" else y.permute(2, 0, 1)
            z_view = (
                z.permute(2, 0, 1)
                if layout == "matching"
                else z.permute(0, 2, 1)
                if layout == "mismatched"
                else z
            )
            result = torch.cat((x + y_view, x + z_view), 0)
            return result if target is None else result.to(target)

        decisions, graphs = [], []
        original = self.shared_read_cat._cat_inputs_share_read
        original_init = GraphLowering.__init__

        def record(inputs):
            result = original(inputs)
            decisions.append(result)
            return result

        def record_init(graph, *args, **kwargs):
            original_init(graph, *args, **kwargs)
            self.assertFalse(hasattr(graph, "pending_shared_read_cats"))
            self.assertFalse(hasattr(graph, "no_fuse_with_reduction"))
            graphs.append(graph)

        with (
            patch.object(self.shared_read_cat, "_cat_inputs_share_read", record),
            patch.object(GraphLowering, "__init__", record_init),
            config.patch({"triton.tiling_prevents_pointwise_fusion": True}),
        ):
            actual, code, kernels = self.compile_cat(fn, args)
        with patch.object(self.shared_read_cat, "_cat_inputs_share_read", return_value=False):
            expected, old_code, old_kernels = self.compile_cat(fn, args)
        admitted = layout in ("matching", "contiguous")
        self.assertTrue(decisions)
        self.assertEqual(decisions, [admitted] * len(decisions))
        self.assert_same_bits(actual, expected)
        self.assert_same_bits(actual, fn(*args))
        self.assertEqual(kernels, 1)
        self.assertEqual(old_kernels, 1)
        self.assertEqual(code.count("tl.store("), 2 if admitted else 1)
        self.assertEqual(old_code.count("tl.store("), 1)
        self.assertTrue(graphs)
        for graph in graphs:
            self.assertFalse(getattr(graph, "pending_shared_read_cats", None))
            self.assertEqual(hasattr(graph, "no_fuse_with_reduction"), admitted)
            self.assertEqual(
                hasattr(graph, "pending_shared_read_cats"),
                admitted and target is not None,
            )

    @requires_gpu_and_triton
    @parametrize("cast", [False, True])
    def test_disabled_hooks(self, device, cast):
        from torch._inductor import graph as graph_module, scheduler as scheduler_module
        from torch._inductor.graph import GraphLowering

        graphs = []
        original_init = GraphLowering.__init__
        original_import = builtins.__import__

        def record_init(graph, *args, **kwargs):
            original_init(graph, *args, **kwargs)
            graphs.append(graph)

        def checked_import(name, *args, **kwargs):
            if name.rsplit(".", 1)[-1] == "ppu_shared_read_cat":
                raise AssertionError("Disabled hooks must not import ppu_shared_read_cat")
            return original_import(name, *args, **kwargs)

        def fn(x):
            result = torch.cat((x + 1, x * 2), -1)
            return (result.bfloat16() if cast else result), (x * x).sum(-1)

        args = (T(17, 33, device=device),)
        with (
            patch.object(lowering, "is_ppu_sm89", return_value=False),
            patch.object(graph_module, "is_ppu_sm89", return_value=False),
            patch.object(scheduler_module, "is_ppu_sm89", return_value=False),
            patch.object(GraphLowering, "__init__", record_init),
            patch.object(builtins, "__import__", checked_import),
        ):
            actual, _, _ = self.compile_cat(fn, args)
        with patch.object(self.shared_read_cat, "_cat_inputs_share_read", return_value=False):
            expected, _, _ = self.compile_cat(fn, args)
        for a, b in zip(actual, expected):
            self.assert_same_bits(a, b)
        self.assertTrue(graphs)
        for graph in graphs:
            self.assertFalse(hasattr(graph, "pending_shared_read_cats"))
            self.assertFalse(hasattr(graph, "no_fuse_with_reduction"))

    @requires_gpu_and_triton
    @parametrize("target", [torch.float16, torch.bfloat16])
    def test_forced_realization(self, device, target):
        def force(graph):
            for node in graph.nodes:
                if node.target == aten.cat.default:
                    node.meta["inductor_realize_to_strides"] = True

        def fn(x):
            return torch.cat((x + 1, x * 2), -1).to(target)

        args = (T(17, 33, device=device),)
        with config.patch(post_grad_custom_post_pass=force):
            actual, _, _ = self.compile_cat(fn, args)
            with patch.object(self.shared_read_cat, "_cat_inputs_share_read", return_value=False):
                expected, _, _ = self.compile_cat(fn, args)
        self.assert_same_bits(actual, expected)
        self.assert_same_bits(actual, fn(*args))


class SharedReadCatUnitTests(InductorTestCase):
    @parametrize(
        "case",
        [
            "contiguous", "matching", "offsets", "mismatch", "one_permuted",
            "broadcast_matching", "broadcast_mismatch", "multiple_patterns",
            "indirect", "star",
        ],
    )
    def test_memory_patterns(self, case):
        import sympy
        from torch._inductor import ppu_shared_read_cat
        from torch._inductor.dependencies import MemoryDep, StarDep
        from torch._inductor.sizevars import SizeVarAllocator
        from torch._inductor.virtualized import V
        from torch.utils._ordered_set import OrderedSet

        variables = sympy.symbols("d0:3", integer=True)
        d0, d1, d2 = variables
        size = tuple(map(sympy.Integer, (32, 64, 128)))

        def dep(name, index):
            return MemoryDep(name, index, variables, size)

        full = dep("shared", 8192 * d0 + 128 * d1 + d2)
        perm = 8192 * d0 + d1 + 64 * d2
        other = d0 + 4096 * d1 + 32 * d2
        left, right = [full], [full]
        expected = case in ("contiguous", "matching", "offsets", "broadcast_matching")
        if case in ("matching", "offsets", "mismatch", "one_permuted", "multiple_patterns"):
            left.append(dep("left", perm))
            if case != "one_permuted":
                right.append(
                    dep(
                        "right",
                        other if case == "mismatch"
                        else perm + (7 if case == "offsets" else 0),
                    )
                )
            if case == "multiple_patterns":
                left.append(dep("third", other))
                right.append(dep("fourth", other))
        elif case.startswith("broadcast"):
            left.append(dep("left", d2))
            right.append(dep("right", d2 if case == "broadcast_matching" else d1))
        elif case == "indirect":
            left.append(dep("left", sympy.Symbol("indirect0", integer=True)))
        elif case == "star":
            left.append(StarDep("left"))
        with V.set_graph_handler(SimpleNamespace(sizevars=SizeVarAllocator())):
            self.assertEqual(
                ppu_shared_read_cat._cat_read_patterns_compatible(
                    [OrderedSet(left), OrderedSet(right)],
                    sympy.Integer(32 * 64 * 128),
                ),
                expected,
            )

    @parametrize("ppu", ["missing", None, False, "test-ppu"])
    def test_actual_device_gate(self, ppu):
        with patch.dict(torch.version.__dict__):
            if ppu == "missing":
                torch.version.__dict__.pop("ppu", None)
            else:
                torch.version.ppu = ppu
            for device in (None, torch.device("cpu"), torch.device("cuda:1")):
                for capability in ((8, 0), (8, 9), (9, 0)):
                    with patch.object(
                        torch.cuda, "get_device_capability", return_value=capability
                    ) as query:
                        expected = (
                            bool(ppu) and ppu != "missing"
                            and device is not None and device.type == "cuda"
                            and capability == (8, 9)
                        )
                        self.assertEqual(is_ppu_sm89(device), expected)
                        if (
                            bool(ppu) and ppu != "missing"
                            and device is not None and device.type == "cuda"
                        ):
                            query.assert_called_once_with(device)
                        else:
                            query.assert_not_called()


instantiate_parametrized_tests(SharedReadCatUnitTests)
instantiate_device_type_tests(SharedReadCatGuardTests, globals(), only_for=GPU_TYPE)
instantiate_device_type_tests(SharedReadCatTests, globals(), only_for=GPU_TYPE)


if __name__ == "__main__":
    from torch._inductor.test_case import run_tests

    if HAS_GPU_AND_TRITON:
        run_tests(needs="filelock")
