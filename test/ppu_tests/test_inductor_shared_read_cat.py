# Owner(s): ["module: inductor"]
import ast
import builtins
import inspect
import os
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch, PropertyMock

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

                original = self.shared_read_cat._cat_inputs_share_read
                decisions = []

                def record(inputs):
                    decision = original(inputs)
                    decisions.append(decision)
                    return decision

                admitted = not torch.__version__.startswith("2.11.")
                with config.patch(post_grad_custom_post_pass=tuple_inputs):
                    with patch.object(self.shared_read_cat, "_cat_inputs_share_read", record):
                        actual, code, kernels = self.compile_cat(fn, (x,))
                    with patch.object(
                        self.shared_read_cat, "_cat_inputs_share_read", return_value=False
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

                        original = self.shared_read_cat._cat_inputs_share_read
                        decisions = []

                        def record(inputs):
                            decision = original(inputs)
                            decisions.append(decision)
                            return decision

                        admitted = limit is None or limit >= io_count
                        with config.patch(max_fusion_unique_io_buffers=limit):
                            with patch.object(self.shared_read_cat, "_cat_inputs_share_read", record):
                                actual, code, kernels = self.compile_cat(
                                    fn, (x, y, z, scalar)
                                )
                            with patch.object(
                                self.shared_read_cat, "_cat_inputs_share_read", return_value=False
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
                        self.shared_read_cat, "_cat_inputs_share_read", return_value=False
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
                            with patch.object(self.shared_read_cat, "_cat_inputs_share_read", return_value=False):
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
                            with patch.object(self.shared_read_cat, "_cat_inputs_share_read", return_value=False):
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
            with patch.object(self.shared_read_cat, "_cat_inputs_share_read", return_value=False):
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
            patch.object(self.shared_read_cat, "is_triton", return_value=True),
        ):
            self.assertFalse(self.shared_read_cat._cat_inputs_share_read([object(), object()]))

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

                    original = self.shared_read_cat._cat_inputs_share_read
                    decisions = []

                    def record(inputs):
                        decision = original(inputs)
                        decisions.append(decision)
                        return decision

                    with patch.object(self.shared_read_cat, "_cat_inputs_share_read", record):
                        actual, code, kernels = self.compile_cat(fn, (x,))
                    self.assertTrue(decisions)
                    self.assertEqual(decisions, [admitted] * len(decisions))
                    self.assertEqual(actual.stride(), fn(x).stride())
                    self.assertEqual(kernels, 1)
                    self.assertEqual(code.count("tl.store("), 2 if admitted else 1)
                    with patch.object(self.shared_read_cat, "_cat_inputs_share_read", return_value=False):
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

                original = self.shared_read_cat._cat_inputs_share_read
                decisions = []

                def record(inputs):
                    decision = original(inputs)
                    decisions.append(decision)
                    return decision

                with config.patch(score_fusion_memory_threshold=threshold):
                    with patch.object(self.shared_read_cat, "_cat_inputs_share_read", record):
                        actual, code, kernels = self.compile_cat(fn, (x, y))
                    self.assertTrue(decisions)
                    self.assertEqual(decisions, [admitted] * len(decisions))
                    self.assertEqual(kernels, 1)
                    self.assertEqual(code.count("tl.store("), 2 if admitted else 1)
                    with patch.object(self.shared_read_cat, "_cat_inputs_share_read", return_value=False):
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
    def test_realized_shared_producer_preserves_rounding(self):
        # A shared producer with enough fan-in and multiple users is materialized
        # by the baseline realize-on-reuse heuristic, introducing a BF16 rounding
        # boundary. The optimization must not fuse across it and recompute the
        # value in FP32, which would drop that rounding (PR130 counterexample).
        def fn(x0, x1, x2, x3, x4):
            s = x0 * 1.125 + x1 + x2 + x3 + x4
            return torch.cat((s + 1, s - 1)).float()

        for shape in ((1024,), (17, 1024)):
            with self.subTest(shape=shape):
                x0 = torch.full(shape, 1.0078125, dtype=torch.bfloat16, device=DEVICE)
                zeros = [
                    torch.zeros(shape, dtype=torch.bfloat16, device=DEVICE)
                    for _ in range(4)
                ]
                args = (x0, *zeros)
                result, code, kernels = self.compile_cat(fn, args)
                reference, old_code, old_kernels = self.compile_cat(
                    fn, args, force_pointwise=True
                )
                self.assert_same_bits(result, reference)
                self.assertEqual(kernels, old_kernels)

    @requires_gpu_and_triton
    def test_loop_ordering_disabled_no_extra_kernel(self):
        # With loop_ordering_after_fusion disabled, branches whose reads differ in
        # multiplicity can pick divergent loop orders. The optimization must not
        # split the cat into more kernels than the plain pointwise cat (PR192
        # counterexample).
        def fn(x, y, z, u, v):
            a = x + y.transpose(1, 2)
            b = x + z.transpose(1, 2) + u.transpose(1, 2) + v.transpose(1, 2)
            return torch.cat((a, b), 0)

        args = (
            T(32, 64, 128),
            T(32, 128, 64),
            T(32, 128, 64),
            T(32, 128, 64),
            T(32, 128, 64),
        )
        with config.patch(loop_ordering_after_fusion=False):
            result, code, kernels = self.compile_cat(fn, args)
            reference, old_code, old_kernels = self.compile_cat(
                fn, args, force_pointwise=True
            )
        self.assert_same_bits(result, reference)
        self.assertEqual(kernels, old_kernels)

    @requires_gpu_and_triton
    def test_branch_local_realized_producer_preserves_rounding(self):
        # A realized producer read by only one cat branch also carries a BF16
        # rounding boundary; the admission guard must inspect both branches'
        # reads, not just the shared ones (PR193/PR194 counterexample).
        def fn(x, a0, a1, a2, a3, a4):
            s = a0 * 1.125 + a1 + a2 + a3 + a4
            return torch.cat((x + s, x * 2), 0).float(), s

        for shape in ((1024,), (17, 1024)):
            with self.subTest(shape=shape):
                x = torch.ones(shape, dtype=torch.bfloat16, device=DEVICE)
                a0 = torch.full(
                    shape, 1.0078125, dtype=torch.bfloat16, device=DEVICE
                )
                zeros = [
                    torch.zeros(shape, dtype=torch.bfloat16, device=DEVICE)
                    for _ in range(4)
                ]
                args = (x, a0, *zeros)
                result, code, kernels = self.compile_cat(fn, args)
                reference, old_code, old_kernels = self.compile_cat(
                    fn, args, force_pointwise=True
                )
                self.assert_same_bits(result[0], reference[0])
                self.assert_same_bits(result[1], reference[1])
                self.assertEqual(kernels, old_kernels)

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


class SharedReadCatKillSwitchTests(TestCase):
    compile_cat = SharedReadCatTests.compile_cat
    assert_same_bits = SharedReadCatTests.assert_same_bits

    def test_kill_switch_flag_definition(self):
        source = inspect.getsource(self.shared_read_cat)
        tree = ast.parse(source)
        assignment = next(
            node
            for node in tree.body
            if isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name)
                and target.id == "_PPU_SHARED_READ_CAT_OPT_DISABLED"
                for target in node.targets
            )
        )
        expected = ast.parse(
            'os.environ.get("PYTORCH_DISABLE_PPU_SHARED_READ_CAT_OPT") == "1"',
            mode="eval",
        ).body
        self.assertEqual(ast.dump(assignment.value), ast.dump(expected))

    @parametrize("disabled", [False, True])
    def test_kill_switch_entry_guards(self, device, disabled):
        graph = SimpleNamespace()
        node = SimpleNamespace(users={})
        with (
            patch.object(
                self.shared_read_cat, "_PPU_SHARED_READ_CAT_OPT_DISABLED", disabled
            ),
            patch.object(
                type(self.shared_read_cat.V),
                "graph",
                new_callable=PropertyMock,
                return_value=graph,
            ),
        ):
            self.assertIsNone(
                self.shared_read_cat.try_shared_read_cat(
                    [],
                    0,
                    has_multi_consumers=False,
                    horizontal_fuse_cat=True,
                    fusable_reduction=False,
                )
            )
            self.assertIs(
                self.shared_read_cat.try_pushdown_terminal_cast(None, torch.float16),
                None,
            )
            self.assertEqual(
                self.shared_read_cat.is_pending_shared_read_cat(graph, node, object()),
                False,
            )
            self.assertIs(
                self.shared_read_cat.can_fuse_with_reduction(None, None), True
            )
            self.shared_read_cat.clear_pending_cat(graph, node)
        self.assertFalse(hasattr(graph, "pending_shared_read_cats"))
        self.assertFalse(hasattr(graph, "no_fuse_with_reduction"))

    @requires_gpu_and_triton
    @parametrize("width", [1024, 1025])
    @parametrize("target", [torch.float16, torch.bfloat16, torch.float64])
    def test_kill_switch_disabled_compile(self, device, width, target):
        def fn(x):
            return torch.cat((x + 1, x * 2), -1).to(target)

        args = (T(17, width, device=device),)
        with config.patch(comprehensive_padding=True):
            with patch.object(
                self.shared_read_cat, "_PPU_SHARED_READ_CAT_OPT_DISABLED", True
            ):
                actual, code, kernels = self.compile_cat(fn, args)
            with patch.object(
                self.shared_read_cat, "_cat_inputs_share_read", return_value=False
            ):
                expected, reference_code, reference_kernels = self.compile_cat(fn, args)
        self.assert_same_bits(actual, expected)
        self.assert_same_bits(actual, fn(*args))
        self.assertEqual(kernels, 1)
        self.assertEqual(reference_kernels, 1)
        self.assertEqual(code.count("tl.store("), 1)
        self.assertEqual(reference_code.count("tl.store("), 1)
        self.assertEqual(code.count("empty_strided_cuda("), 1)
        self.assertEqual(
            code.splitlines()[1:], reference_code.splitlines()[1:]
        )

    @parametrize("value", [None, "1", "0", "true"])
    def test_kill_switch_env_probe(self, device, value):
        env = os.environ.copy()
        env.pop("PYTORCH_DISABLE_PPU_SHARED_READ_CAT_OPT", None)
        if value is not None:
            env["PYTORCH_DISABLE_PPU_SHARED_READ_CAT_OPT"] = value
        # Default the probe source root to the loaded helper's location so the
        # test is self-contained on a plain installation; an explicitly
        # supplied overlay checkout still takes precedence.
        helper_file = os.path.abspath(self.shared_read_cat.__file__)
        env.setdefault(
            "PPU_TORCH_SRC",
            os.path.dirname(os.path.dirname(os.path.dirname(helper_file))),
        )
        # Reuse the exact source overlay so the probe reads the tested module,
        # not the installed wheel copy.
        probe_code = (
            "import importlib.abc, importlib.util, os, sys\n"
            "from pathlib import Path\n"
            "src = Path(os.environ['PPU_TORCH_SRC'])\n"
            "modules = {'torch._inductor.' + name for name in "
            "('graph', 'lowering', 'scheduler', 'utils', 'ppu_shared_read_cat')}\n"
            "class Finder(importlib.abc.MetaPathFinder):\n"
            "    def find_spec(self, fullname, path=None, target=None):\n"
            "        if fullname in modules:\n"
            "            source = src / (fullname.replace('.', '/') + '.py')\n"
            "            if source.is_file():\n"
            "                return importlib.util.spec_from_file_location(fullname, source)\n"
            "        return None\n"
            "sys.meta_path.insert(0, Finder())\n"
            "from torch._inductor import ppu_shared_read_cat as m\n"
            "print(m._PPU_SHARED_READ_CAT_OPT_DISABLED)\n"
        )
        probe = subprocess.run(
            [sys.executable, "-I", "-c", probe_code],
            env=env,
            capture_output=True,
            text=True,
            timeout=600,
        )
        self.assertEqual(probe.returncode, 0, probe.stderr)
        self.assertEqual(probe.stdout.strip(), str(value == "1"))


instantiate_parametrized_tests(SharedReadCatUnitTests)
instantiate_device_type_tests(SharedReadCatGuardTests, globals(), only_for=GPU_TYPE)
instantiate_device_type_tests(SharedReadCatKillSwitchTests, globals(), only_for=GPU_TYPE)
instantiate_device_type_tests(SharedReadCatTests, globals(), only_for=GPU_TYPE)


if __name__ == "__main__":
    from torch._inductor.test_case import run_tests

    if HAS_GPU_AND_TRITON:
        run_tests(needs="filelock")
