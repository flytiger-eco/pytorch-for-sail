# Owner(s): ["module: inductor"]
import ast
import inspect
import textwrap
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
import torch._inductor.config as config
from torch._inductor import lowering, metrics
from torch._inductor.test_case import TestCase as InductorTestCase
from torch._inductor.utils import is_ppu_sm89, run_and_get_code
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
)
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.inductor_utils import GPU_TYPE, HAS_GPU_AND_TRITON
from torch.testing._internal.triton_utils import requires_gpu_and_triton


aten = torch.ops.aten
DEVICE = GPU_TYPE


def T(*size, dtype=torch.float32, device=DEVICE, grad=False):
    return torch.randn(size, dtype=dtype, device=device, requires_grad=grad)


class TestCase(InductorTestCase):
    device = DEVICE


class SharedReadCatTests(TestCase):
    def setUp(self):
        super().setUp()
        if not HAS_GPU_AND_TRITON or not is_ppu_sm89(torch.device(DEVICE)):
            self.skipTest("Shared-read cat optimization requires PPU SM89")

    def compile_cat(self, fn, args, *, force_pointwise=False, dynamic=False):
        torch._dynamo.reset()
        metrics.reset()
        with config.patch(force_pointwise_cat=force_pointwise, fx_graph_cache=False):
            result, code = run_and_get_code(
                torch.compile(fn, fullgraph=True, dynamic=dynamic), *args
            )
        return result, "\n".join(code), metrics.generated_kernel_count

    @requires_gpu_and_triton
    def test_tuple_cat_inputs(self):
        for cast in (False, True):
            with self.subTest(cast=cast):
                x = T(32)
                rewritten = []

                def tuple_inputs(graph):
                    for node in graph.nodes:
                        if node.target == aten.cat.default:
                            node.args = (tuple(node.args[0]), *node.args[1:])
                            rewritten.append(node)

                def fn(x):
                    result = torch.cat((x + 1, x * 2), 0)
                    return result.bfloat16() if cast else result

                original = lowering._cat_inputs_share_read
                decisions = []

                def record(inputs):
                    decision = original(inputs)
                    decisions.append(decision)
                    return decision

                admitted = not torch.__version__.startswith("2.11.")
                with config.patch(post_grad_custom_post_pass=tuple_inputs):
                    with patch.object(lowering, "_cat_inputs_share_read", record):
                        actual, code, kernels = self.compile_cat(fn, (x,))
                    with patch.object(
                        lowering, "_cat_inputs_share_read", return_value=False
                    ):
                        expected, _, _ = self.compile_cat(fn, (x,))
                self.assertTrue(rewritten)
                self.assertTrue(decisions)
                self.assertEqual(decisions, [admitted] * len(decisions))
                self.assert_same_bits(actual, expected)
                self.assertEqual(kernels, 1)
                self.assertEqual(code.count("tl.store("), 2 if admitted else 1)

    @requires_gpu_and_triton
    def test_shared_read_unique_io_limit(self):
        for extra, io_count in ((0, 3), (1, 4), (2, 5), (3, 4)):
            for limit in (None, io_count - 1, io_count):
                for cast in (False, True):
                    with self.subTest(extra=extra, limit=limit, cast=cast):
                        x, y, z, scalar = T(32), T(32), T(32), T(1)

                        def fn(x, y, z, scalar):
                            if extra == 1:
                                a, b = x + y, x * y
                            elif extra == 2:
                                a, b = x + y, x * z
                            elif extra == 3:
                                a, b = x + scalar, x * scalar
                            else:
                                a, b = x + 1, x * 2
                            result = torch.cat((a, b), 0)
                            return result.bfloat16() if cast else result

                        original = lowering._cat_inputs_share_read
                        decisions = []

                        def record(inputs):
                            decision = original(inputs)
                            decisions.append(decision)
                            return decision

                        admitted = limit is None or limit >= io_count
                        with config.patch(max_fusion_unique_io_buffers=limit):
                            with patch.object(lowering, "_cat_inputs_share_read", record):
                                actual, code, kernels = self.compile_cat(
                                    fn, (x, y, z, scalar)
                                )
                            with patch.object(
                                lowering, "_cat_inputs_share_read", return_value=False
                            ):
                                expected, _, _ = self.compile_cat(
                                    fn, (x, y, z, scalar)
                                )
                        self.assertTrue(decisions)
                        self.assertEqual(decisions, [admitted] * len(decisions))
                        self.assert_same_bits(actual, expected)
                        self.assertEqual(kernels, 1)
                        self.assertEqual(code.count("tl.store("), 2 if admitted else 1)

    @requires_gpu_and_triton
    def test_pending_cat_lookup(self):
        from torch._inductor.graph import GraphLowering

        for count in (4, 8):
            with self.subTest(count=count):
                mappings = []
                node_counts = []

                class PendingRecords(dict):
                    def __init__(self):
                        super().__init__()
                        self.scanned = 0
                        self.lookups = 0
                        self.peak = 0

                    def values(self):
                        for record in super().values():
                            self.scanned += 1
                            yield record

                    def get(self, key, default=None):
                        self.lookups += 1
                        return super().get(key, default)

                    def __setitem__(self, key, value):
                        super().__setitem__(key, value)
                        self.peak = max(self.peak, len(self))

                original_init = GraphLowering.__init__

                def record_init(graph, *args, **kwargs):
                    original_init(graph, *args, **kwargs)
                    records = PendingRecords()
                    graph.pending_shared_read_cats = records
                    mappings.append(records)

                def postpone_casts(graph):
                    cats = [
                        node for node in graph.nodes if node.target == aten.cat.default
                    ]
                    self.assertEqual(len(cats), count)
                    anchor = cats[-1]
                    for cat in cats:
                        cast = next(iter(cat.users))
                        self.assertEqual(
                            cast.target, torch.ops.prims.convert_element_type.default
                        )
                        anchor.append(cast)
                        anchor = cast
                    graph.lint()
                    node_counts.append(len(list(graph.nodes)))

                def fn(x):
                    cats = [
                        torch.cat((x + i + 1, x * (i + 2)), 0) for i in range(count)
                    ]
                    return tuple(cat.bfloat16() for cat in cats)

                x = T(32)
                with config.patch(post_grad_custom_post_pass=postpone_casts):
                    with patch.object(GraphLowering, "__init__", record_init):
                        actual, code, _ = self.compile_cat(fn, (x,))
                    with patch.object(
                        lowering, "_cat_inputs_share_read", return_value=False
                    ):
                        expected, _, _ = self.compile_cat(fn, (x,))
                for a, b in zip(actual, expected):
                    self.assert_same_bits(a, b)
                self.assertTrue(mappings)
                self.assertTrue(node_counts)
                self.assertEqual(max(record.peak for record in mappings), count)
                self.assertEqual(sum(record.scanned for record in mappings), 0)
                self.assertGreater(sum(record.lookups for record in mappings), 0)
                self.assertLessEqual(
                    sum(record.lookups for record in mappings), sum(node_counts)
                )
                self.assertTrue(all(not record for record in mappings))
                self.assertEqual(code.count("tl.store("), 2 * count)

    @requires_gpu_and_triton
    def test_terminal_cast_padding(self):
        for width in (1025, 1100):
            for target in (torch.float16, torch.bfloat16):
                for dim in (1, -1):
                    with self.subTest(width=width, target=target, dim=dim):
                        x = T(17, width)

                        def fn(x):
                            return torch.cat((x + 1, x * 2), dim).to(target)

                        with config.patch(comprehensive_padding=True, pad_outputs=False):
                            actual, code, kernels = self.compile_cat(fn, (x,))
                            with patch.object(lowering, "_cat_inputs_share_read", return_value=False):
                                expected, _, _ = self.compile_cat(fn, (x,))
                        self.assert_same_bits(actual, expected)
                        self.assertEqual(actual.stride(), fn(x).stride())
                        self.assertEqual(kernels, 1)
                        self.assertEqual(code.count("tl.load("), 1)
                        self.assertEqual(code.count("tl.store("), 2)

    @requires_gpu_and_triton
    def test_terminal_cast_precision_emulation(self):
        for source in (torch.float64, torch.float32, torch.float16, torch.bfloat16):
            for target in (torch.float16, torch.bfloat16):
                for emulate in (False, True):
                    with self.subTest(source=source, target=target, emulate=emulate):
                        midpoint = 1 + (2**-11 if target == torch.float16 else 2**-8)
                        epsilon = 2**-25 if target == torch.float16 else 2**-22
                        x = torch.full((16,), midpoint, device=T(1).device, dtype=source)

                        def fn(x):
                            return torch.cat((x + epsilon, x - epsilon), 0).to(target)

                        with config.patch(emulate_precision_casts=emulate):
                            actual, code, kernels = self.compile_cat(fn, (x,))
                            with patch.object(lowering, "_cat_inputs_share_read", return_value=False):
                                expected, _, _ = self.compile_cat(fn, (x,))
                        self.assert_same_bits(actual, expected)
                        if emulate and source == torch.float64 and target == torch.float16:
                            self.assertEqual(actual[:16], torch.full_like(actual[:16], 1 + 2**-10))
                            self.assertEqual(actual[16:], torch.ones_like(actual[16:]))
                        self.assertEqual(kernels, 1)
                        self.assertEqual(code.count("tl.store("), 2)

        x = torch.full((16,), 2**-11 + 2**-30, device=T(1).device, dtype=torch.float64)

        def fn(x):
            return torch.cat((x + 1, x * 2), 0).half()

        with config.patch(emulate_precision_casts=True):
            actual, _, _ = self.compile_cat(fn, (x,))
            with patch.object(lowering, "_cat_inputs_share_read", return_value=False):
                expected, _, _ = self.compile_cat(fn, (x,))
        self.assert_same_bits(actual, expected)
        self.assertEqual(actual[:16], torch.full_like(actual[:16], 1 + 2**-10))

    def test_non_cat_fx_inputs(self):
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        node = graph.call_function(aten.constant_pad_nd.default, (x, [0, 1], 0))
        graph.output(node)
        with (
            lowering.V.set_current_node(node),
            patch.object(lowering, "is_triton", return_value=True),
        ):
            self.assertFalse(lowering._cat_inputs_share_read([object(), object()]))

    @requires_gpu_and_triton
    def test_ambiguous_channels_last(self):
        for shape, admitted in [
            ((2, 1, 3, 5), False),
            ((2, 1, 3, 5, 7), False),
            ((2, 2, 3, 5), True),
            ((2, 2, 3, 5, 7), True),
        ]:
            for cast in (False, True):
                with self.subTest(shape=shape, cast=cast):
                    x = T(*shape)
                    self.assertTrue(x.is_contiguous())
                    self.assertEqual(
                        x.is_contiguous(memory_format=torch.channels_last)
                        or x.is_contiguous(memory_format=torch.channels_last_3d),
                        not admitted,
                    )

                    def fn(x):
                        result = torch.cat((x + 1, x * 2), 1)
                        return result.to(torch.bfloat16) if cast else result

                    original = lowering._cat_inputs_share_read
                    decisions = []

                    def record(inputs):
                        decision = original(inputs)
                        decisions.append(decision)
                        return decision

                    with patch.object(lowering, "_cat_inputs_share_read", record):
                        actual, code, kernels = self.compile_cat(fn, (x,))
                    self.assertTrue(decisions)
                    self.assertEqual(decisions, [admitted] * len(decisions))
                    self.assertEqual(actual.stride(), fn(x).stride())
                    self.assertEqual(kernels, 1)
                    self.assertEqual(code.count("tl.store("), 2 if admitted else 1)
                    with patch.object(lowering, "_cat_inputs_share_read", return_value=False):
                        expected, _, _ = self.compile_cat(fn, (x,))
                    self.assert_same_bits(actual, expected)

    @requires_gpu_and_triton
    def test_shared_read_memory_threshold(self):
        for dtype, numel, threshold, two_inputs, admitted in [
            (torch.float32, 2, 10, False, False),
            (torch.float32, 2, 8, False, True),
            (torch.float32, 2, 9, False, False),
            (torch.float32, 3, 10, False, True),
            (torch.float16, 4, 10, False, False),
            (torch.float16, 5, 10, False, True),
            (torch.float32, 2, 16, True, True),
            (torch.float32, 2, 17, True, False),
        ]:
            with self.subTest(dtype=dtype, numel=numel, threshold=threshold, two_inputs=two_inputs):
                x, y = T(numel, dtype=dtype), T(numel, dtype=dtype)

                def fn(x, y):
                    if two_inputs:
                        return torch.cat((x + y, x * y), 0).to(torch.bfloat16)
                    return torch.cat((x + 1, x * 2), 0).to(torch.bfloat16)

                original = lowering._cat_inputs_share_read
                decisions = []

                def record(inputs):
                    decision = original(inputs)
                    decisions.append(decision)
                    return decision

                with config.patch(score_fusion_memory_threshold=threshold):
                    with patch.object(lowering, "_cat_inputs_share_read", record):
                        actual, code, kernels = self.compile_cat(fn, (x, y))
                    self.assertTrue(decisions)
                    self.assertEqual(decisions, [admitted] * len(decisions))
                    self.assertEqual(kernels, 1)
                    self.assertEqual(code.count("tl.store("), 2 if admitted else 1)
                    with patch.object(lowering, "_cat_inputs_share_read", return_value=False):
                        expected, _, _ = self.compile_cat(fn, (x, y))
                    self.assert_same_bits(actual, expected)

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
        original = lowering._cat_inputs_share_read
        for name, fn, args, dynamic in cases:
            with self.subTest(name=name):
                decisions = []

                def record(inputs):
                    decision = original(inputs)
                    decisions.append(decision)
                    return decision

                with patch.object(lowering, "_cat_inputs_share_read", record):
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
                original = lowering._cat_inputs_share_read

                def fn(x):
                    s = x.sigmoid()
                    result = torch.cat((s * x, s + x), -1)
                    return result.to(torch.bfloat16) if cast else result

                def record(inputs):
                    decision = original(inputs)
                    decisions.append(decision)
                    return decision

                def backend(gm, inputs):
                    with patch.object(lowering, "_cat_inputs_share_read", record):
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
                    with patch.object(lowering, "_cat_inputs_share_read", return_value=False):
                        expected, _, _ = self.compile_cat(fn, (x, target))
                    self.assert_same_bits(actual, expected)
                    self.assertEqual(kernels, 1)
                    self.assertEqual(code.count("tl.store("), 2)

        for source in (torch.float16, torch.bfloat16):
            x = torch.arange(65536, device=DEVICE, dtype=torch.int32).to(torch.int16)
            x = x.view(source).reshape(64, 1024)
            actual, _, _ = self.compile_cat(fn, (x, torch.bfloat16))
            with patch.object(lowering, "_cat_inputs_share_read", return_value=False):
                expected, _, _ = self.compile_cat(fn, (x, torch.bfloat16))
            self.assert_same_bits(actual, expected)

    @requires_gpu_and_triton
    def test_type_promotion_terminal_cast(self):
        def fn(x):
            # Existing rounding on the FP16 branch must precede the FP32 type promotion of cat.
            return torch.cat((x * 1.125 + 0.25, x.float() * 0.875 - 0.25), -1).to(torch.bfloat16)

        x = T(17, 33, dtype=torch.float16)
        actual, code, kernels = self.compile_cat(fn, (x,))
        with patch.object(lowering, "_cat_inputs_share_read", return_value=False):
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
            with patch.object(lowering, "_cat_inputs_share_read", return_value=False):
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
                    with patch.object(lowering, "_cat_inputs_share_read", return_value=False):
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


@contextmanager
def ppu_version(value):
    with patch.dict(torch.version.__dict__):
        if value == "missing":
            torch.version.__dict__.pop("ppu", None)
        else:
            torch.version.ppu = value
        yield


class SharedReadCatAdmissionTests(TestCase):
    @parametrize("target", ["graph", "cast"])
    def test_pending_operations_have_outer_gate(self, target):
        from torch._inductor.graph import GraphLowering

        function = {
            "graph": GraphLowering.run_node,
            "cast": lowering._convert_element_type,
        }[target]
        tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
        parents = {
            child: parent
            for parent in ast.walk(tree)
            for child in ast.iter_child_nodes(parent)
        }

        def has_outer_gate(node):
            while node in parents:
                parent = parents[node]
                if isinstance(parent, ast.If) and node in parent.body:
                    for call in ast.walk(parent.test):
                        if not isinstance(call, ast.Call) or not isinstance(
                            call.func, ast.Name
                        ):
                            continue
                        if call.func.id == "is_ppu_sm89":
                            return True
                node = parent
            return False

        operations = [
            node
            for node in ast.walk(tree)
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in ("get", "pop")
                and isinstance(node.func.value, ast.Attribute)
                and node.func.value.attr == "pending_shared_read_cats"
            ) or (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id in ("pending", "pending_cat")
                and node.attr == "result"
            ) or (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "_create_shared_read_cat"
            )
        ]
        self.assertTrue(operations)
        for node in operations:
            with self.subTest(operation=ast.unparse(node)):
                self.assertTrue(has_outer_gate(node))

    @parametrize("target", ["graph", "cast", "scheduler"])
    def test_optimization_gates_use_sm89(self, target):
        from torch._inductor.graph import GraphLowering
        from torch._inductor.scheduler import Scheduler

        function = {
            "graph": GraphLowering.run_node,
            "cast": lowering._convert_element_type,
            "scheduler": Scheduler._can_fuse,
        }[target]
        tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
        calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
        self.assertTrue(
            any(isinstance(call.func, ast.Name) and call.func.id == "is_ppu_sm89"
                for call in calls)
        )
        for call in calls:
            if (
                isinstance(call.func, ast.Name)
                and call.func.id == "getattr"
                and len(call.args) > 1
                and ast.unparse(call.args[0]) == "torch.version"
                and isinstance(call.args[1], ast.Constant)
            ):
                self.assertNotEqual(call.args[1].value, "ppu")

    @parametrize("ppu,device,capability,enabled", [
        ("missing", "cuda:1", (8, 9), False),
        (None, "cuda:1", (8, 9), False),
        (False, "cuda:1", (8, 9), False),
        ("test-ppu", "cuda:1", (8, 0), False),
        ("test-ppu", "cuda:1", (8, 6), False),
        ("test-ppu", "cuda:1", (8, 9), True),
        ("test-ppu", "cuda:1", (9, 0), False),
        ("test-ppu", "cuda:1", (10, 0), False),
        ("test-ppu", "cpu", (8, 9), False),
        ("test-ppu", None, (8, 9), False),
    ])
    def test_graph_cleanup_gate(self, ppu, device, capability, enabled):
        from torch._inductor.graph import GraphLowering

        tree = ast.parse(textwrap.dedent(inspect.getsource(GraphLowering.run_node)))
        cleanup = next(
            node for node in ast.walk(tree)
            if isinstance(node, ast.If) and any(
                isinstance(statement, ast.Expr)
                and isinstance(statement.value, ast.Call)
                and isinstance(statement.value.func, ast.Attribute)
                and statement.value.func.attr == "pop"
                and isinstance(statement.value.func.value, ast.Attribute)
                and statement.value.func.value.attr == "pending_shared_read_cats"
                for statement in node.body
            )
        )
        device = torch.device(device) if device is not None else None
        result = (
            lowering.TensorBox.create(
                lowering.ir.InputBuffer(
                    name="input",
                    layout=lowering.ir.FixedLayout(device, torch.float32, [32], [1]),
                )
            ) if device is not None else None
        )
        node = object()
        record = object()
        records = {node: record}
        namespace = {
            "self": SimpleNamespace(pending_shared_read_cats=records),
            "n": node,
            "result": result,
            "TensorBox": lowering.TensorBox,
            "is_ppu_sm89": is_ppu_sm89,
            "torch": torch,
        }
        with ppu_version(ppu), patch.object(
            torch.cuda, "get_device_capability", return_value=capability
        ) as query:
            exec(compile(ast.Module(body=[cleanup], type_ignores=[]),
                         "<graph pending cleanup>", "exec"), namespace)
        self.assertEqual(records, {} if enabled else {node: record})
        if ppu == "test-ppu" and device is not None and device.type == "cuda":
            query.assert_called_once_with(device)
        else:
            query.assert_not_called()

    @parametrize("ppu", ["missing", None, False])
    def test_non_ppu_complex_cast_keeps_original_fallback(self, ppu):
        x = lowering.TensorBox.create(
            lowering.ir.InputBuffer(
                name="input",
                layout=lowering.ir.FixedLayout(
                    torch.device("cpu"), torch.complex64, [32], [1]
                ),
            )
        )
        with (
            ppu_version(ppu),
            lowering.V.set_graph_handler(SimpleNamespace()),
            patch.object(lowering, "config", SimpleNamespace()),
            patch.object(lowering, "empty_like", return_value=x) as empty,
            patch.object(lowering.ir.InplaceCopyFallback, "create") as copy,
            patch.object(lowering, "to_dtype") as convert,
        ):
            result = lowering._convert_element_type(x, torch.float32)
        self.assertIs(result, x)
        empty.assert_called_once_with(x, dtype=torch.float32)
        copy.assert_called_once_with(x, x)
        convert.assert_not_called()

    @parametrize("ppu", ["missing", None, False, "test-ppu"])
    @parametrize("capability", [(8, 0), (8, 6), (8, 9), (9, 0), (10, 0)])
    def test_device_gate(self, ppu, capability):
        device = torch.device("cuda:1")
        with ppu_version(ppu), patch.object(
            torch.cuda, "get_device_capability", return_value=capability
        ) as query:
            self.assertEqual(
                is_ppu_sm89(device), ppu == "test-ppu" and capability == (8, 9)
            )
            if ppu == "test-ppu":
                query.assert_called_once_with(device)
            else:
                query.assert_not_called()

    @parametrize("device", [None, "cpu", "xpu", "meta"])
    @parametrize("backend", ["cpp", "triton"])
    def test_non_cuda_gate(self, device, backend):
        device = torch.device(device) if device is not None else None
        with ppu_version("test-ppu"), config.patch(cpu_backend=backend), patch.object(
            torch.cuda, "get_device_capability"
        ) as query:
            self.assertFalse(is_ppu_sm89(device))
            query.assert_not_called()

    @parametrize("backend", ["cpp", "triton"])
    def test_cpu_cat_fallback(self, backend):
        inputs = [
            lowering.TensorBox.create(
                lowering.ir.InputBuffer(
                    name=f"input_{index}",
                    layout=lowering.ir.FixedLayout(torch.device("cpu"), torch.float32, [32], [1]),
                )
            )
            for index in range(2)
        ]
        graph = Mock()
        graph.sizevars.statically_known_equals.return_value = False
        graph.sizevars.shape_env.evaluate_expr.side_effect = int
        storage = Mock(spec=lowering.ir.StorageBox)
        with (
            ppu_version("test-ppu"),
            config.patch(cpu_backend=backend, force_pointwise_cat=False),
            lowering.V.set_graph_handler(graph),
            patch.object(lowering.ir.ConcatKernel, "create", return_value=storage) as create,
            patch.object(lowering, "_cat_inputs_share_read") as admission,
            patch.object(torch.cuda, "get_device_capability") as query,
        ):
            result = lowering.cat(inputs)
        self.assertIs(result.data, storage)
        create.assert_called_once_with(inputs, 0)
        admission.assert_not_called()
        query.assert_not_called()

    @parametrize("ppu,capability", [
        ("missing", (8, 9)), (None, (8, 9)), (False, (8, 9)),
        ("test-ppu", (8, 0)), ("test-ppu", (8, 6)),
        ("test-ppu", (9, 0)), ("test-ppu", (10, 0)),
    ])
    @parametrize("with_state", [False, True])
    def test_disabled_cast_preserves_pending_state(self, ppu, capability, with_state):
        x = lowering.TensorBox.create(
            lowering.ir.InputBuffer(
                name="input",
                layout=lowering.ir.FixedLayout(torch.device("cuda:1"), torch.float32, [32], [1]),
            )
        )
        pending = Mock(spec=dict)
        graph = (
            SimpleNamespace(pending_shared_read_cats=pending)
            if with_state else SimpleNamespace()
        )
        with (
            ppu_version(ppu),
            patch.object(
                torch.cuda, "get_device_capability", return_value=capability
            ) as query,
            lowering.V.set_graph_handler(graph),
            patch.object(lowering, "to_dtype", return_value=x) as convert,
            patch.object(lowering, "_create_shared_read_cat") as create,
        ):
            result = lowering._convert_element_type(x, torch.bfloat16)
        self.assertIs(result, convert.return_value)
        pending.pop.assert_not_called()
        create.assert_not_called()
        if ppu == "test-ppu":
            query.assert_called_once_with(x.get_device())
        else:
            query.assert_not_called()

    @parametrize("ppu,capability,enabled", [
        ("missing", (8, 9), False), (None, (8, 9), False),
        (False, (8, 9), False), ("test-ppu", (8, 0), False),
        ("test-ppu", (8, 6), False), ("test-ppu", (8, 9), True),
        ("test-ppu", (9, 0), False), ("test-ppu", (10, 0), False),
    ])
    def test_scheduler_gate(self, ppu, capability, enabled):
        from torch._inductor.scheduler import BaseSchedulerNode, Scheduler
        from torch.utils._ordered_set import OrderedSet

        nodes = [Mock(spec=BaseSchedulerNode) for _ in range(2)]
        for node in nodes:
            node.get_device.return_value = torch.device("cuda:1")
            node.get_buffer_names.return_value = OrderedSet(["cat_buffer"])
        nodes[0].is_reduction.return_value = False
        nodes[1].is_reduction.return_value = True
        scheduler = Mock(spec=Scheduler)
        scheduler._has_multi_stream_nodes.side_effect = RuntimeError("baseline reached")
        graph = (
            SimpleNamespace(no_fuse_with_reduction=OrderedSet(["cat_buffer"]))
            if enabled else SimpleNamespace()
        )
        with (
            ppu_version(ppu),
            patch.object(
                torch.cuda, "get_device_capability", return_value=capability
            ) as query,
            lowering.V.set_graph_handler(graph),
        ):
            if enabled:
                self.assertFalse(Scheduler._can_fuse(scheduler, *nodes))
                scheduler._has_multi_stream_nodes.assert_not_called()
            else:
                with self.assertRaisesRegex(RuntimeError, "baseline reached"):
                    Scheduler._can_fuse(scheduler, *nodes)
        if ppu == "test-ppu":
            query.assert_called_once_with(nodes[0].get_device())
        else:
            query.assert_not_called()


class SharedReadCatIsolationTests(TestCase):
    @requires_gpu_and_triton
    @parametrize("ppu,capability", [
        ("missing", (8, 9)), (None, (8, 9)), (False, (8, 9)),
        ("test-ppu", (8, 0)), ("test-ppu", (8, 6)),
        ("test-ppu", (9, 0)), ("test-ppu", (10, 0)),
    ])
    def test_disabled_backend(self, device, ppu, capability):
        from torch._inductor.graph import GraphLowering

        graphs = []
        original_init = GraphLowering.__init__
        original_gate = lowering.is_ppu_sm89

        class PendingRecords(dict):
            def __init__(self):
                super().__init__()
                self.lookups = 0
                self.pops = 0
                self.insertions = 0

            def get(self, *args):
                self.lookups += 1
                return super().get(*args)

            def pop(self, *args):
                self.pops += 1
                return super().pop(*args)

            def __setitem__(self, key, value):
                self.insertions += 1
                return super().__setitem__(key, value)

        def record_init(graph, *args, **kwargs):
            original_init(graph, *args, **kwargs)
            graph.pending_shared_read_cats = PendingRecords()
            graphs.append(graph)

        def device_gate(device):
            # Mock only the admission query, not Triton's compilation architecture.
            with patch.object(torch.cuda, "get_device_capability", return_value=capability):
                return original_gate(device)

        x = T(17, 33, device=device)
        for cast in (False, True):
            with self.subTest(cast=cast):
                def fn(x):
                    s = x.sigmoid()
                    result = torch.cat((s * x, s + x), -1)
                    if cast:
                        result = result.bfloat16()
                    return result, (x * x).sum(-1, keepdim=True)

                with (
                    ppu_version(ppu),
                    config.patch(realize_opcount_threshold=15),
                    patch.object(GraphLowering, "__init__", record_init),
                    patch.object(lowering, "is_ppu_sm89", device_gate),
                    patch.object(lowering, "_create_shared_read_cat") as create,
                    patch.object(lowering, "_cat_inputs_share_read") as admission,
                ):
                    actual, code, kernels = SharedReadCatTests.compile_cat(self, fn, (x,))
                    with patch.object(lowering, "_cat_inputs_share_read", return_value=False):
                        expected, base_code, base_kernels = SharedReadCatTests.compile_cat(
                            self, fn, (x,)
                        )
                create.assert_not_called()
                admission.assert_not_called()
                for a, b in zip(actual, expected):
                    SharedReadCatTests.assert_same_bits(self, a, b)
                self.assertEqual(kernels, base_kernels)
                self.assertEqual(code.count("tl.load("), base_code.count("tl.load("))
                self.assertEqual(code.count("tl.store("), base_code.count("tl.store("))
        self.assertTrue(graphs)
        for graph in graphs:
            self.assertFalse(graph.no_fuse_with_reduction)
            records = graph.pending_shared_read_cats
            self.assertFalse(records)
            self.assertEqual(records.insertions, 0)
            self.assertEqual(records.pops, 0)
            self.assertEqual(records.lookups, 0)


instantiate_parametrized_tests(SharedReadCatAdmissionTests)
instantiate_device_type_tests(SharedReadCatIsolationTests, globals(), only_for=GPU_TYPE)


if __name__ == "__main__":
    from torch._inductor.test_case import run_tests

    run_tests(needs="filelock")
