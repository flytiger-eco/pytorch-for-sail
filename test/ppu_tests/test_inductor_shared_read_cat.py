# Owner(s): ["module: inductor"]
import ast
import builtins
import inspect
import os
import subprocess
import sys
import textwrap
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch, PropertyMock

import torch
import torch._inductor.config as config
from torch._inductor import lowering, metrics
from torch._inductor.test_case import TestCase as InductorTestCase
from torch._inductor.utils import is_ppu_sm80_or_sm89, run_and_get_code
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
        if not HAS_GPU_AND_TRITON or not is_ppu_sm80_or_sm89(torch.device(DEVICE)):
            self.skipTest("Shared-read cat optimization requires PPU SM80/SM89")
        from torch._inductor import ppu_shared_read_cat

        self.shared_read_cat = ppu_shared_read_cat

    def compile_cat(self, fn, args, *, force_pointwise=False, dynamic=False):
        torch._dynamo.reset()
        metrics.reset()
        with config.patch(force_pointwise_cat=force_pointwise, fx_graph_cache=False):
            result, code = run_and_get_code(
                torch.compile(fn, fullgraph=True, dynamic=dynamic), *args
            )
        return result, "\n".join(code), metrics.generated_kernel_count

    @requires_gpu_and_triton
    def test_lazy_state_lifecycle(self):
        from torch._inductor.graph import GraphLowering

        original_init = GraphLowering.__init__
        for admitted in (False, True):
            for cast in (False, True):
                with self.subTest(admitted=admitted, cast=cast):
                    graphs = []

                    def record_init(graph, *args, **kwargs):
                        original_init(graph, *args, **kwargs)
                        self.assertFalse(hasattr(graph, "pending_shared_read_cats"))
                        self.assertFalse(hasattr(graph, "no_fuse_with_reduction"))
                        graphs.append(graph)

                    def fn(x):
                        result = torch.cat((x + 1, x * 2), -1)
                        return result.bfloat16() if cast else result

                    x = T(17, 33)
                    with (
                        patch.object(GraphLowering, "__init__", record_init),
                        config.patch(max_fusion_size=64 if admitted else 1),
                    ):
                        actual, _, _ = self.compile_cat(fn, (x,))
                    self.assertEqual(actual, fn(x))
                    self.assertTrue(graphs)
                    self.assertEqual(
                        any(hasattr(graph, "no_fuse_with_reduction") for graph in graphs),
                        admitted,
                    )
                    self.assertEqual(
                        any(hasattr(graph, "pending_shared_read_cats") for graph in graphs),
                        admitted and cast,
                    )
                    for graph in graphs:
                        self.assertFalse(getattr(graph, "pending_shared_read_cats", None))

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

                original_setattr = GraphLowering.__setattr__

                def record_state(graph, name, value):
                    if name == "pending_shared_read_cats":
                        self.assertEqual(value, {})
                        value = PendingRecords()
                        mappings.append(value)
                    original_setattr(graph, name, value)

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
                    with patch.object(GraphLowering, "__setattr__", record_state):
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

    @requires_gpu_and_triton
    def test_nonterminal_extern_consumer(self):
        # Non-terminal cat feeding extern kernels (mm/addmm/bmm/...) must hit:
        # extern consumers materialize a contiguous buffer anyway, so the
        # horizontal slice-writer fusion is pure win. Pointwise/reduction
        # consumers stay rejected (baseline can fuse them vertically).
        x = T(64, 128)
        w = T(256, 64)
        w2 = T(256, 64)
        bias = T(64)

        def cat_mm(x, w):
            return torch.cat((x * 2, x + 1), -1) @ w

        def cat_addmm(x, w, bias):
            return torch.addmm(bias, torch.cat((x * 2, x + 1), -1), w)

        def cat_multi_mm(x, w, w2):
            z = torch.cat((x * 2, x + 1), -1)
            return z @ w + z @ w2

        hit_cases = [
            ("cat_mm", cat_mm, (x, w)),
            ("cat_addmm", cat_addmm, (x, w, bias)),
            ("cat_multi_mm", cat_multi_mm, (x, w, w2)),
        ]
        for name, fn, args in hit_cases:
            with self.subTest(name=name):
                result, code, kernels = self.compile_cat(fn, args)
                reference, _, _ = self.compile_cat(fn, args, force_pointwise=True)
                self.assertEqual(kernels, 1)
                self.assertEqual(code.count("tl.store("), 2)
                self.assert_same_bits(result, reference)

        miss_cases = [
            # reduction consumer: baseline vertical fusion may win
            ("cat_reduce", lambda x: torch.cat((x * 2, x + 1), -1).sum(-1), (x,)),
            # mixed extern + pointwise consumers: not all users extern/output
            (
                "cat_mixed_users",
                lambda x, w: (
                    (z := torch.cat((x * 2, x + 1), -1)) @ w,
                    z.cos(),
                ),
                (x, w),
            ),
        ]
        original = self.shared_read_cat._cat_inputs_share_read
        for name, fn, args in miss_cases:
            with self.subTest(name=name):
                decisions = []

                def record(inputs):
                    decision = original(inputs)
                    decisions.append(decision)
                    return decision

                with patch.object(self.shared_read_cat, "_cat_inputs_share_read", record):
                    result, _, _ = self.compile_cat(fn, args)
                self.assertFalse(any(decisions), decisions)
                self.assertEqual(result, fn(*args))


class SharedReadCatTilingTests(TestCase):
    compile_cat = SharedReadCatTests.compile_cat
    assert_same_bits = SharedReadCatTests.assert_same_bits

    @requires_gpu_and_triton
    @parametrize("shape", [(32, 64, 128), (16, 32, 64)])
    @parametrize("layout", ["mismatched", "matching", "contiguous", "one_permuted"])
    @parametrize("target", [None, torch.float16, torch.bfloat16, torch.float64])
    def test_producer_read_patterns(self, device, shape, layout, target):
        if not is_ppu_sm80_or_sm89(torch.device(device)):
            self.skipTest("Shared-read cat optimization requires PPU SM80/SM89")
        from torch._inductor import ppu_shared_read_cat
        from torch._inductor.graph import GraphLowering

        self.shared_read_cat = ppu_shared_read_cat
        a, b, c = shape
        y_shape = shape if layout == "contiguous" else (b, c, a)
        z_shape = (
            (b, c, a) if layout == "matching"
            else (a, c, b) if layout == "mismatched"
            else shape
        )
        args = (
            T(*shape, device=device),
            T(*y_shape, device=device),
            T(*z_shape, device=device),
        )
        self.assertTrue(all(arg.is_contiguous() for arg in args))

        def fn(x, y, z):
            y_view = y if layout == "contiguous" else y.permute(2, 0, 1)
            z_view = (
                z.permute(2, 0, 1) if layout == "matching"
                else z.permute(0, 2, 1) if layout == "mismatched"
                else z
            )
            result = torch.cat((x + y_view, x + z_view), 0)
            return result if target is None else result.to(target)

        decisions, graphs = [], []
        original_check = ppu_shared_read_cat._cat_inputs_share_read
        original_init = GraphLowering.__init__

        def record_check(inputs):
            result = original_check(inputs)
            decisions.append(result)
            return result

        def record_init(graph, *args, **kwargs):
            original_init(graph, *args, **kwargs)
            self.assertFalse(hasattr(graph, "no_fuse_with_reduction"))
            self.assertFalse(hasattr(graph, "pending_shared_read_cats"))
            graphs.append(graph)

        with (
            torch.no_grad(),
            config.patch({"triton.tiling_prevents_pointwise_fusion": True}),
        ):
            with (
                patch.object(ppu_shared_read_cat, "_cat_inputs_share_read", record_check),
                patch.object(GraphLowering, "__init__", record_init),
            ):
                actual, code, kernels = self.compile_cat(fn, args)
            with patch.object(ppu_shared_read_cat, "_cat_inputs_share_read", return_value=False):
                expected, old_code, old_kernels = self.compile_cat(fn, args)
            eager = fn(*args)
        admitted = layout in ("matching", "contiguous")
        self.assertTrue(decisions)
        self.assertEqual(decisions, [admitted] * len(decisions))
        self.assert_same_bits(actual, expected)
        self.assert_same_bits(actual, eager)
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


@contextmanager
def ppu_version(value):
    with patch.dict(torch.version.__dict__):
        if value == "missing":
            torch.version.__dict__.pop("ppu", None)
        else:
            torch.version.ppu = value
        yield


@contextmanager
def forbid_shared_read_cat_import():
    original_import = builtins.__import__

    def checked_import(name, *args, **kwargs):
        if name.rsplit(".", 1)[-1] == "ppu_shared_read_cat":
            raise AssertionError("PPU shared-read cat implementation must not be imported")
        return original_import(name, *args, **kwargs)

    with patch.object(builtins, "__import__", checked_import):
        yield


class SharedReadCatAdmissionTests(TestCase):
    @parametrize("case,expected", [
        ("contiguous", True), ("matching", True), ("offsets", True),
        ("mismatch", False), ("one_permuted", False),
        ("broadcast_matching", True), ("broadcast_mismatch", False),
        ("multiple_patterns", False), ("indirect", False), ("star", False),
    ])
    def test_read_pattern_compatibility(self, case, expected):
        import sympy

        from torch._inductor import ppu_shared_read_cat
        from torch._inductor.dependencies import MemoryDep, StarDep
        from torch._inductor.sizevars import SizeVarAllocator
        from torch.utils._ordered_set import OrderedSet

        variables = sympy.symbols("d0:3", integer=True)
        d0, d1, d2 = variables
        size = tuple(map(sympy.Integer, (32, 64, 128)))
        numel = sympy.Integer(32 * 64 * 128)
        common = MemoryDep("x", 8192 * d0 + 128 * d1 + d2, variables, size)
        permuted = MemoryDep("y", d0 + 2048 * d1 + 32 * d2, variables, size)
        other = MemoryDep("z", 8192 * d0 + d1 + 64 * d2, variables, size)
        first, second = OrderedSet([common]), OrderedSet([common])
        if case in ("matching", "offsets"):
            first.add(permuted)
            second.add(permuted.rename({"y": "z"}))
            if case == "offsets":
                first.add(MemoryDep("y", permuted.index + numel, variables, size))
        elif case == "mismatch":
            first.add(permuted)
            second.add(other)
        elif case == "one_permuted":
            first.add(permuted)
        elif case.startswith("broadcast"):
            first.add(MemoryDep("y", d1, variables[:2], size[:2]))
            second.add(
                MemoryDep("z", d1, variables[:2], size[:2])
                if case == "broadcast_matching" else MemoryDep("z", d2, variables, size)
            )
        elif case == "multiple_patterns":
            first.update([permuted, other])
            second.update([permuted, other])
        elif case == "indirect":
            first.add(MemoryDep("y", sympy.Symbol("indirect0"), variables, size))
        elif case == "star":
            first.add(StarDep("y"))
        graph = SimpleNamespace(sizevars=SizeVarAllocator())
        with lowering.V.set_graph_handler(graph):
            self.assertEqual(
                ppu_shared_read_cat._cat_read_patterns_compatible([first, second], numel),
                expected,
            )
        self.assertFalse(hasattr(graph, "no_fuse_with_reduction"))
        self.assertFalse(hasattr(graph, "pending_shared_read_cats"))

    def test_lazy_state_initialization(self):
        from torch._inductor.graph import GraphLowering

        gm = torch.fx.symbolic_trace(lambda x: x + 1)
        with forbid_shared_read_cat_import():
            graph = GraphLowering(gm)
        self.assertFalse(hasattr(graph, "pending_shared_read_cats"))
        self.assertFalse(hasattr(graph, "no_fuse_with_reduction"))
        for name in (
            "PendingSharedReadCat", "_cat_terminal_cast",
            "_cat_inputs_share_read", "_create_shared_read_cat",
        ):
            self.assertFalse(hasattr(lowering, name))

    @parametrize("target", ["graph", "cast", "cat", "scheduler"])
    def test_pending_operations_have_outer_gate(self, target):
        from torch._inductor.graph import GraphLowering
        from torch._inductor.scheduler import Scheduler

        function = {
            "graph": GraphLowering.run_node,
            "cast": lowering._convert_element_type,
            "cat": lowering.cat,
            "scheduler": Scheduler._can_fuse,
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
                if (
                    isinstance(parent, ast.If)
                    and node in parent.body
                    and isinstance(parent.test, ast.Call)
                    and isinstance(parent.test.func, ast.Name)
                    and parent.test.func.id == "is_ppu_sm80_or_sm89"
                ):
                    return True
                node = parent
            return False

        hooks = {
            "graph": {"clear_pending_cat", "is_pending_shared_read_cat"},
            "cast": {"try_pushdown_terminal_cast"},
            "cat": {"try_shared_read_cat"},
            "scheduler": {"can_fuse_with_reduction"},
        }[target]
        calls = [
            node for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in hooks
        ]
        imports = [
            node for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom)
            and node.module == "ppu_shared_read_cat"
        ]
        self.assertEqual({call.func.id for call in calls}, hooks)
        self.assertEqual({name.name for node in imports for name in node.names}, hooks)
        for node in calls + imports:
            with self.subTest(operation=ast.unparse(node)):
                self.assertTrue(has_outer_gate(node))
        states = {"pending_shared_read_cats", "no_fuse_with_reduction"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                self.assertNotIn(node.attr, states)
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "getattr"
                and len(node.args) > 1
                and isinstance(node.args[1], ast.Constant)
            ):
                self.assertNotIn(node.args[1].value, states)
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.If)
                and isinstance(node.test, ast.Call)
                and isinstance(node.test.func, ast.Name)
                and node.test.func.id == "is_ppu_sm80_or_sm89"
            ):
                self.assertEqual(len(node.body), 2)
                self.assertIsInstance(node.body[0], ast.ImportFrom)
                self.assertEqual(node.body[0].module, "ppu_shared_read_cat")
                if target == "graph":
                    self.assertIsInstance(parents[node], ast.With)

    @parametrize("target", ["graph", "cast", "cat", "scheduler"])
    def test_optimization_gates_use_sm80_or_sm89(self, target):
        from torch._inductor.graph import GraphLowering
        from torch._inductor.scheduler import Scheduler

        function = {
            "graph": GraphLowering.run_node,
            "cast": lowering._convert_element_type,
            "scheduler": Scheduler._can_fuse,
            "cat": lowering.cat,
        }[target]
        tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
        calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
        parents = {
            child: parent
            for parent in ast.walk(tree)
            for child in ast.iter_child_nodes(parent)
        }
        for call in calls:
            if isinstance(call.func, ast.Name) and call.func.id == "is_ppu_sm80_or_sm89":
                self.assertIsInstance(parents[call], ast.If)
                self.assertIs(parents[call].test, call)
        self.assertTrue(
            any(isinstance(call.func, ast.Name) and call.func.id == "is_ppu_sm80_or_sm89"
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

    @parametrize("target", ["graph", "cast", "cat", "scheduler"])
    def test_minimal_hook_counts(self, target):
        from torch._inductor.graph import GraphLowering
        from torch._inductor.scheduler import Scheduler

        function = {
            "graph": GraphLowering.run_node,
            "cast": lowering._convert_element_type,
            "cat": lowering.cat,
            "scheduler": Scheduler._can_fuse,
        }[target]
        tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
        gates = [
            node for node in ast.walk(tree)
            if isinstance(node, ast.If)
            and isinstance(node.test, ast.Call)
            and isinstance(node.test.func, ast.Name)
            and node.test.func.id == "is_ppu_sm80_or_sm89"
        ]
        self.assertEqual(len(gates), 2 if target == "graph" else 1)
        for gate in gates:
            imports = [node for node in gate.body if isinstance(node, ast.ImportFrom)]
            self.assertEqual(len(imports), 1)
            name = imports[0].names[0].name
            calls = [
                node for node in ast.walk(gate)
                if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == name
            ]
            self.assertEqual(len(calls), 1)
            self.assertFalse(gate.orelse)

    @parametrize("hook", ["clear_pending_cat", "is_pending_shared_read_cat"])
    @parametrize("kind", ["none", "tuple", "list", "integer", "object"])
    def test_graph_non_tensor_hooks(self, hook, kind):
        from torch._inductor.graph import GraphLowering

        result = {
            "none": None,
            "tuple": (),
            "list": [],
            "integer": 1,
            "object": Mock(get_device=Mock(side_effect=AssertionError("unexpected device query"))),
        }[kind]
        tree = ast.parse(textwrap.dedent(inspect.getsource(GraphLowering.run_node)))
        gate = next(
            node for node in ast.walk(tree)
            if isinstance(node, ast.If)
            and isinstance(node.test, ast.Call)
            and isinstance(node.test.func, ast.Name)
            and node.test.func.id == "is_ppu_sm80_or_sm89"
            and any(
                isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                and call.func.id == hook for call in ast.walk(node)
            )
        )
        node, record = object(), object()
        records = {node: record}
        namespace = {
            "__name__": "torch._inductor.graph",
            "__package__": "torch._inductor",
            "self": SimpleNamespace(pending_shared_read_cats=records),
            "n": node,
            "result": result,
            "pending_shared_read_cat": False,
            "TensorBox": lowering.TensorBox,
            "is_ppu_sm80_or_sm89": is_ppu_sm80_or_sm89,
        }
        with (
            ppu_version("test-ppu"),
            forbid_shared_read_cat_import(),
            patch.object(torch.cuda, "get_device_capability") as query,
        ):
            exec(compile(ast.Module(body=[gate], type_ignores=[]),
                         "<graph non-tensor hook>", "exec"), namespace)
        self.assertEqual(records, {node: record})
        self.assertFalse(namespace["pending_shared_read_cat"])
        query.assert_not_called()
        if kind == "object":
            result.get_device.assert_not_called()

    @parametrize("users", [0, 1, 2])
    @parametrize("state", ["missing", "empty", "unrelated", "identity_miss", "match"])
    def test_pending_lookup_hook(self, users, state):
        from torch._inductor import ppu_shared_read_cat

        result = object()
        consumers = [object() for _ in range(users)]
        node = SimpleNamespace(users=dict.fromkeys(consumers))
        records = Mock(spec=dict)
        records.get.return_value = (
            None if state == "unrelated"
            else SimpleNamespace(result=result if state == "match" else object())
        )
        graph = SimpleNamespace()
        if state != "missing":
            graph.pending_shared_read_cats = {} if state == "empty" else records
        before = vars(graph).copy()
        self.assertEqual(
            ppu_shared_read_cat.is_pending_shared_read_cat(graph, node, result),
            users == 1 and state == "match",
        )
        if users == 1 and state not in ("missing", "empty"):
            records.get.assert_called_once_with(consumers[0])
        else:
            records.get.assert_not_called()
        records.values.assert_not_called()
        records.pop.assert_not_called()
        self.assertEqual(set(vars(graph)), set(before))
        for name, value in before.items():
            self.assertIs(vars(graph)[name], value)

    @parametrize("has_multi_consumers", [False, True])
    @parametrize("horizontal_fuse_cat", [False, True])
    @parametrize("fusable_reduction", [False, True])
    def test_shared_read_cat_hook_admission(
        self, has_multi_consumers, horizontal_fuse_cat, fusable_reduction
    ):
        from torch._inductor import ppu_shared_read_cat

        inputs = [object(), object()]
        expected = object()
        graph = SimpleNamespace()
        admitted = not has_multi_consumers and horizontal_fuse_cat and not fusable_reduction
        with (
            lowering.V.set_graph_handler(graph),
            lowering.V.set_current_node(object()),
            patch.object(ppu_shared_read_cat, "_cat_inputs_share_read", return_value=True) as check,
            patch.object(ppu_shared_read_cat, "_cat_terminal_cast", return_value=None),
            patch.object(ppu_shared_read_cat, "_create_shared_read_cat", return_value=expected) as create,
        ):
            result = ppu_shared_read_cat.try_shared_read_cat(
                inputs, 0,
                has_multi_consumers=has_multi_consumers,
                horizontal_fuse_cat=horizontal_fuse_cat,
                fusable_reduction=fusable_reduction,
            )
        self.assertIs(result, expected if admitted else None)
        if admitted:
            check.assert_called_once_with(inputs)
            create.assert_called_once_with(inputs, 0)
        else:
            check.assert_not_called()
            create.assert_not_called()
        self.assertEqual(vars(graph), {})

    @parametrize("reductions", [(False, False), (False, True), (True, False), (True, True)])
    @parametrize("overlap", [False, True])
    @parametrize("with_state", [False, True])
    def test_reduction_fusion_hook(self, reductions, overlap, with_state):
        from torch._inductor import ppu_shared_read_cat, scheduler
        from torch.utils._ordered_set import OrderedSet

        nodes = [Mock(spec=scheduler.BaseSchedulerNode) for _ in range(2)]
        for node, reduction in zip(nodes, reductions):
            node.is_reduction.return_value = reduction
            node.get_buffer_names.return_value = OrderedSet(["cat_buffer" if overlap else "other"])
        graph = (
            SimpleNamespace(no_fuse_with_reduction=OrderedSet(["cat_buffer"]))
            if with_state else SimpleNamespace()
        )
        blocked = with_state and overlap and any(reductions)
        with lowering.V.set_graph_handler(graph), patch.object(scheduler, "WhyNoFuse") as why:
            self.assertEqual(ppu_shared_read_cat.can_fuse_with_reduction(*nodes), not blocked)
        if blocked:
            why.assert_called_once_with(*nodes)
            why.return_value.assert_called_once_with("shared-read cat preserves independent reduction")
        else:
            why.assert_not_called()
        self.assertFalse(hasattr(graph, "pending_shared_read_cats"))

    @parametrize("ppu,capability,enabled", [
        ("missing", (8, 9), False), (None, (8, 9), False),
        (False, (8, 9), False), ("test-ppu", (8, 0), True),
        ("test-ppu", (8, 6), False), ("test-ppu", (8, 9), True),
        ("test-ppu", (9, 0), False), ("test-ppu", (10, 0), False),
    ])
    @parametrize("with_state", [False, True])
    @parametrize("match", [False, True])
    def test_graph_lookup_gate(self, ppu, capability, enabled, with_state, match):
        from torch._inductor.graph import GraphLowering

        tree = ast.parse(textwrap.dedent(inspect.getsource(GraphLowering.run_node)))
        gate = next(
            node for node in ast.walk(tree)
            if isinstance(node, ast.If)
            and isinstance(node.test, ast.Call)
            and isinstance(node.test.func, ast.Name)
            and node.test.func.id == "is_ppu_sm80_or_sm89"
            and any(
                isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                and call.func.id == "is_pending_shared_read_cat" for call in ast.walk(node)
            )
        )
        result = lowering.TensorBox.create(lowering.ir.InputBuffer(
            name="input",
            layout=lowering.ir.FixedLayout(torch.device("cuda:1"), torch.float32, [32], [1]),
        ))
        user = object()
        node = SimpleNamespace(users={user: None})
        records = {user: SimpleNamespace(result=result if match else object())}
        graph = SimpleNamespace(pending_shared_read_cats=records) if with_state else SimpleNamespace()
        namespace = {
            "__name__": "torch._inductor.graph",
            "__package__": "torch._inductor",
            "self": graph,
            "n": node,
            "result": result,
            "pending_shared_read_cat": False,
            "TensorBox": lowering.TensorBox,
            "is_ppu_sm80_or_sm89": is_ppu_sm80_or_sm89,
        }
        with (
            ppu_version(ppu),
            patch.object(torch.cuda, "get_device_capability", return_value=capability) as query,
            nullcontext() if enabled else forbid_shared_read_cat_import(),
        ):
            exec(compile(ast.Module(body=[gate], type_ignores=[]),
                         "<graph pending lookup>", "exec"), namespace)
        self.assertEqual(namespace["pending_shared_read_cat"], enabled and with_state and match)
        self.assertEqual(len(records), 1)
        if not with_state:
            self.assertFalse(hasattr(graph, "pending_shared_read_cats"))
        if ppu == "test-ppu":
            query.assert_called_once_with(result.get_device())
        else:
            query.assert_not_called()

    @parametrize("ppu,device,capability,enabled", [
        ("missing", "cuda:1", (8, 9), False),
        (None, "cuda:1", (8, 9), False),
        (False, "cuda:1", (8, 9), False),
        ("test-ppu", "cuda:1", (8, 0), True),
        ("test-ppu", "cuda:1", (8, 6), False),
        ("test-ppu", "cuda:1", (8, 9), True),
        ("test-ppu", "cuda:1", (9, 0), False),
        ("test-ppu", "cuda:1", (10, 0), False),
        ("test-ppu", "cpu", (8, 9), False),
        ("test-ppu", None, (8, 9), False),
    ])
    @parametrize("with_state", [False, True])
    def test_graph_cleanup_gate(self, ppu, device, capability, enabled, with_state):
        from torch._inductor.graph import GraphLowering

        tree = ast.parse(textwrap.dedent(inspect.getsource(GraphLowering.run_node)))
        cleanup = next(
            node for node in ast.walk(tree)
            if (
                isinstance(node, ast.If)
                and isinstance(node.test, ast.Call)
                and isinstance(node.test.func, ast.Name)
                and node.test.func.id == "is_ppu_sm80_or_sm89"
                and any(
                    isinstance(statement, ast.Call)
                    and isinstance(statement.func, ast.Name)
                    and statement.func.id == "clear_pending_cat"
                    for statement in ast.walk(node)
                )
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
        graph = (
            SimpleNamespace(pending_shared_read_cats=records)
            if with_state else SimpleNamespace()
        )
        namespace = {
            "__name__": "torch._inductor.graph",
            "__package__": "torch._inductor",
            "self": graph,
            "n": node,
            "result": result,
            "TensorBox": lowering.TensorBox,
            "is_ppu_sm80_or_sm89": is_ppu_sm80_or_sm89,
        }
        with (
            ppu_version(ppu),
            patch.object(torch.cuda, "get_device_capability", return_value=capability) as query,
            nullcontext() if enabled else forbid_shared_read_cat_import(),
        ):
            exec(compile(ast.Module(body=[cleanup], type_ignores=[]),
                         "<graph pending cleanup>", "exec"), namespace)
        self.assertEqual(records, {} if enabled and with_state else {node: record})
        if not with_state:
            self.assertFalse(hasattr(graph, "pending_shared_read_cats"))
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
                is_ppu_sm80_or_sm89(device),
                ppu == "test-ppu" and capability in ((8, 9), (8, 0)),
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
            self.assertFalse(is_ppu_sm80_or_sm89(device))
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
            forbid_shared_read_cat_import(),
            patch.object(torch.cuda, "get_device_capability") as query,
        ):
            result = lowering.cat(inputs)
        self.assertIs(result.data, storage)
        create.assert_called_once_with(inputs, 0)
        self.assertNotIn("pending_shared_read_cats", vars(graph))
        self.assertNotIn("no_fuse_with_reduction", vars(graph))
        query.assert_not_called()

    def test_sm80_or_sm89_cast_without_pending_state(self):
        from torch._inductor import ppu_shared_read_cat

        x = lowering.TensorBox.create(
            lowering.ir.InputBuffer(
                name="input",
                layout=lowering.ir.FixedLayout(
                    torch.device("cuda:1"), torch.float32, [32], [1]
                ),
            )
        )
        graph = SimpleNamespace()
        with (
            ppu_version("test-ppu"),
            patch.object(torch.cuda, "get_device_capability", return_value=(8, 9)) as query,
            lowering.V.set_graph_handler(graph),
            patch.object(lowering, "to_dtype", return_value=x) as convert,
            patch.object(
                ppu_shared_read_cat,
                "try_pushdown_terminal_cast",
                wraps=ppu_shared_read_cat.try_pushdown_terminal_cast,
            ) as attempt,
        ):
            result = lowering._convert_element_type(x, torch.bfloat16)
        self.assertIs(result, x)
        attempt.assert_called_once_with(x, torch.bfloat16)
        convert.assert_called_once_with(x, torch.bfloat16, copy=True, use_compute_types=True)
        query.assert_called_once_with(x.get_device())
        self.assertEqual(vars(graph), {})

    @parametrize("ppu,capability", [
        ("missing", (8, 9)), (None, (8, 9)), (False, (8, 9)),
        ("test-ppu", (8, 6)),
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
            forbid_shared_read_cat_import(),
        ):
            result = lowering._convert_element_type(x, torch.bfloat16)
        self.assertIs(result, convert.return_value)
        pending.pop.assert_not_called()
        self.assertFalse(hasattr(graph, "no_fuse_with_reduction"))
        if not with_state:
            self.assertFalse(hasattr(graph, "pending_shared_read_cats"))
        if ppu == "test-ppu":
            query.assert_called_once_with(x.get_device())
        else:
            query.assert_not_called()

    @parametrize("ppu,capability,enabled", [
        ("missing", (8, 9), False), (None, (8, 9), False),
        (False, (8, 9), False), ("test-ppu", (8, 0), True),
        ("test-ppu", (8, 6), False), ("test-ppu", (8, 9), True),
        ("test-ppu", (9, 0), False), ("test-ppu", (10, 0), False),
    ])
    @parametrize("with_state", [False, True])
    def test_scheduler_gate(self, ppu, capability, enabled, with_state):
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
            if with_state else SimpleNamespace()
        )
        with (
            ppu_version(ppu),
            patch.object(
                torch.cuda, "get_device_capability", return_value=capability
            ) as query,
            lowering.V.set_graph_handler(graph),
            nullcontext() if enabled else forbid_shared_read_cat_import(),
        ):
            if enabled and with_state:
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
        ("test-ppu", (8, 6)),
        ("test-ppu", (9, 0)), ("test-ppu", (10, 0)),
    ])
    def test_disabled_backend(self, device, ppu, capability):
        from torch._inductor import graph as graph_module, scheduler as scheduler_module
        from torch._inductor.graph import GraphLowering

        graphs = []
        original_init = GraphLowering.__init__
        original_gate = lowering.is_ppu_sm80_or_sm89

        def record_init(graph, *args, **kwargs):
            original_init(graph, *args, **kwargs)
            self.assertFalse(hasattr(graph, "pending_shared_read_cats"))
            self.assertFalse(hasattr(graph, "no_fuse_with_reduction"))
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
                    patch.object(lowering, "is_ppu_sm80_or_sm89", device_gate),
                    patch.object(graph_module, "is_ppu_sm80_or_sm89", device_gate),
                    patch.object(scheduler_module, "is_ppu_sm80_or_sm89", device_gate),
                    forbid_shared_read_cat_import(),
                ):
                    actual, code, kernels = SharedReadCatTests.compile_cat(self, fn, (x,))
                    with patch.object(lowering, "is_ppu_sm80_or_sm89", return_value=False):
                        expected, base_code, base_kernels = SharedReadCatTests.compile_cat(
                            self, fn, (x,)
                        )
                for a, b in zip(actual, expected):
                    SharedReadCatTests.assert_same_bits(self, a, b)
                self.assertEqual(kernels, base_kernels)
                self.assertEqual(code.count("tl.load("), base_code.count("tl.load("))
                self.assertEqual(code.count("tl.store("), base_code.count("tl.store("))
        self.assertTrue(graphs)
        for graph in graphs:
            self.assertFalse(hasattr(graph, "no_fuse_with_reduction"))
            self.assertFalse(hasattr(graph, "pending_shared_read_cats"))


class SharedReadCatKillSwitchTests(TestCase):
    compile_cat = SharedReadCatTests.compile_cat
    assert_same_bits = SharedReadCatTests.assert_same_bits

    def setUp(self):
        super().setUp()
        if not HAS_GPU_AND_TRITON or not is_ppu_sm80_or_sm89(torch.device(DEVICE)):
            self.skipTest("Shared-read cat optimization requires PPU SM80/SM89")
        from torch._inductor import ppu_shared_read_cat

        self.shared_read_cat = ppu_shared_read_cat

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


instantiate_parametrized_tests(SharedReadCatAdmissionTests)
instantiate_device_type_tests(SharedReadCatTilingTests, globals(), only_for=GPU_TYPE)
instantiate_device_type_tests(SharedReadCatIsolationTests, globals(), only_for=GPU_TYPE)
instantiate_device_type_tests(SharedReadCatKillSwitchTests, globals(), only_for=GPU_TYPE)


if __name__ == "__main__":
    from torch._inductor.test_case import run_tests

    run_tests(needs="filelock")
