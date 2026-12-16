# Owner(s): ["module: inductor"]
import ast
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import call, Mock, patch

import torch
import torch.nn.functional as F
from torch._inductor.test_case import TestCase as InductorTestCase
from torch.testing._internal.common_device_type import (
    dtypes,
    instantiate_device_type_tests,
    largeTensorTest,
    onlyCUDA,
)
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    TEST_CUDA,
    TestCase,
)
from torch.utils._triton import has_triton


# Group lengths recovered from the rank-0 M890 TorchTitan profiler traces.
_TRACE_CASES = {
    "deepseek": (
        2048,
        1408,
        (2714, 3588, 3893, 3442, 2750, 2522, 2859, 2660),
        (3971, 1496, 4421, 3724, 3151, 2060, 3779, 2231),
    ),
    "qwen3": (
        2048,
        768,
        (
            497,
            342,
            349,
            630,
            573,
            454,
            586,
            455,
            336,
            410,
            472,
            312,
            409,
            413,
            350,
            569,
            560,
            668,
            548,
            524,
            839,
            456,
            407,
            352,
            479,
            680,
            446,
            505,
            513,
            445,
            269,
            598,
            666,
            280,
            478,
            494,
            698,
            426,
            536,
            463,
            505,
            364,
            425,
            540,
            281,
            464,
            235,
            439,
            704,
            301,
            684,
            647,
            678,
            500,
            358,
            624,
            1020,
            474,
            430,
            530,
            529,
            489,
            521,
            473,
            597,
            598,
            349,
            360,
            448,
            741,
            901,
            514,
            402,
            422,
            357,
            475,
            577,
            510,
            367,
            383,
            702,
            308,
            320,
            505,
            483,
            529,
            480,
            476,
            766,
            756,
            428,
            729,
            560,
            509,
            432,
            175,
            567,
            540,
            877,
            463,
            379,
            432,
            381,
            647,
            425,
            370,
            448,
            520,
            518,
            548,
            1390,
            516,
            621,
            474,
            533,
            643,
            823,
            1142,
            437,
            617,
            486,
            414,
            336,
            548,
            225,
            391,
            571,
            393,
        ),
        (
            7925,
            0,
            16,
            0,
            0,
            0,
            40,
            942,
            0,
            0,
            131,
            0,
            101,
            838,
            0,
            8016,
            41,
            0,
            33,
            0,
            21,
            0,
            0,
            25,
            0,
            32,
            0,
            54,
            0,
            0,
            5,
            0,
            3,
            191,
            53,
            0,
            96,
            10,
            2,
            0,
            0,
            525,
            0,
            10,
            2,
            0,
            1,
            5000,
            20,
            513,
            94,
            0,
            49,
            677,
            0,
            0,
            40,
            0,
            5806,
            957,
            0,
            19,
            2,
            7990,
            412,
            19,
            0,
            0,
            9,
            0,
            0,
            0,
            0,
            0,
            54,
            75,
            0,
            0,
            20,
            1,
            49,
            0,
            0,
            0,
            37,
            6513,
            0,
            4,
            1,
            393,
            0,
            0,
            84,
            0,
            8,
            9,
            0,
            0,
            42,
            0,
            42,
            0,
            25,
            0,
            52,
            18,
            310,
            31,
            0,
            12,
            93,
            84,
            0,
            7461,
            22,
            48,
            11,
            30,
            0,
            1320,
            3,
            0,
            61,
            7826,
            77,
            0,
            0,
            0,
        ),
    ),
    "qwen35": (
        2048,
        512,
        (
            4,
            4,
            13,
            28,
            13,
            12,
            1,
            11,
            28,
            20,
            0,
            3,
            6,
            3,
            14,
            2987,
            5,
            38,
            8,
            10,
            11,
            11,
            16,
            11,
            23,
            6,
            2553,
            9,
            2230,
            12,
            21,
            1369,
        ),
        (
            0,
            0,
            0,
            5024,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            1172,
            0,
            40,
            0,
            0,
            0,
            1,
        ),
    ),
}


@unittest.skipIf(not has_triton(), "Requires Triton")
class TestGroupedMMIsolation(TestCase):
    def setUp(self):
        super().setUp()
        import torch._inductor.lowering  # noqa: F401
        from torch._inductor import utils
        from torch._inductor.kernel import mm_common, mm_grouped

        self.common = mm_common
        self.grouped = mm_grouped
        self.utils = utils

    @parametrize("is_ppu", [None, False, True])
    @parametrize("ctas_per_sm", [1, 2, 4])
    def test_grid(self, is_ppu, ctas_per_sm):
        meta = {"NUM_SMS": 39, "CTAS_PER_SM": ctas_per_sm}
        if is_ppu is not None:
            meta["IS_PPU"] = is_ppu
        expected = (39 * (ctas_per_sm if is_ppu else 1), 1, 1)
        self.assertEqual(self.common.persistent_grouped_mm_grid(meta), expected)
        self.assertEqual(self.common.persistent_grouped_mm_grid.sympy_call(meta), expected)
        self.assertEqual(
            self.common.persistent_grouped_mm_grid({"NUM_SMS": 39}), (39, 1, 1)
        )

    def test_ppu_guards_use_shared_helper(self):
        self.assertIs(self.grouped.is_ppu_sm89, self.utils.is_ppu_sm89)
        self.assertFalse(hasattr(self.common, "is_ppu_sm89"))
        source = Path(self.grouped.__file__).read_text()
        self.assertNotRegex(
            source,
            r"getattr\(torch\.version,\s*['\"]ppu['\"]|torch\.version\.ppu",
        )
        tree = ast.parse(source)
        calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "is_ppu_sm89"
        ]
        gates = [
            node.test
            for node in ast.walk(tree)
            if isinstance(node, ast.If)
            and isinstance(node.test, ast.Call)
            and isinstance(node.test.func, ast.Name)
            and node.test.func.id == "is_ppu_sm89"
        ]
        self.assertGreater(len(calls), 0)
        self.assertEqual(set(calls), set(gates))

    @parametrize("ppu_version", [None, "13.0"])
    @parametrize("cc", [80, 89, 90])
    @parametrize("sms", [39, 68])
    def test_is_big_gpu_ppu(self, ppu_version, cc, sms):
        self.utils.is_big_gpu.cache_clear()
        self.addCleanup(self.utils.is_big_gpu.cache_clear)
        props = SimpleNamespace(cc=cc, multi_processor_count=sms)
        with (
            patch.object(torch.version, "ppu", ppu_version, create=True),
            patch.object(torch.version, "hip", None),
            patch.object(self.utils.DeviceProperties, "create", return_value=props),
        ):
            expected = bool(ppu_version and cc <= 89) or sms >= 68
            self.assertEqual(self.utils.is_big_gpu(torch.device("cuda:0")), expected)

    @parametrize("ppu_version", [None, "13.0"])
    @parametrize("capability", [(8, 0), (8, 6), (8, 9), (9, 0)])
    @parametrize("device_type", [None, "cpu", "cuda"])
    def test_ppu_sm89_helper(self, ppu_version, capability, device_type):
        device = torch.device(device_type) if device_type is not None else None
        self.assertIs(self.grouped.is_ppu_sm89, self.utils.is_ppu_sm89)
        self.assertFalse(hasattr(self.common, "is_ppu_sm89"))
        with (
            patch.object(torch.version, "ppu", ppu_version, create=True),
            patch.object(
                torch.cuda, "get_device_capability", return_value=capability
            ) as get_capability,
        ):
            actual = self.utils.is_ppu_sm89(device)
        queries = bool(ppu_version) and device_type == "cuda"
        self.assertEqual(actual, bool(queries and capability == (8, 9)))
        if queries:
            get_capability.assert_called_once_with(device)
        else:
            get_capability.assert_not_called()

    @parametrize("ppu_version", [None, "13.0"])
    @parametrize("capability", [(8, 0), (8, 9), (9, 0)])
    @parametrize("use_tma_load", [False, True])
    def test_configs(self, ppu_version, capability, use_tma_load):
        device = torch.device("cuda:1")
        with (
            patch.object(torch.version, "ppu", ppu_version, create=True),
            patch.object(torch.version, "hip", None),
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(
                torch.cuda, "get_device_capability", return_value=capability
            ) as get_capability,
        ):
            self.assertIs(self.grouped.grouped_mm_configs(), self.grouped._NV_CONFIGS)
            configs = (
                self.grouped.grouped_mm_ppu_configs(device, use_tma_load)
                if ppu_version
                else self.grouped.grouped_mm_configs()
            )
        if ppu_version and not use_tma_load and capability == (8, 9):
            self.assertIs(configs, self.grouped._PPU_CONFIGS)
            self.assertEqual(len(configs), 576)
            self.assertEqual({c.kwargs["CTAS_PER_SM"] for c in configs}, {1, 2, 4})
            self.assertEqual({c.kwargs["BLOCK_K"] for c in configs}, {32, 64, 128, 256})
        else:
            self.assertIs(configs, self.grouped._NV_CONFIGS)
            self.assertEqual(len(configs), 144)
            for config in configs:
                self.assertNotIn("CTAS_PER_SM", config.kwargs)
        for config in configs:
            self.assertNotIn("EVEN_K", config.kwargs)
        if ppu_version:
            get_capability.assert_called_once_with(device)
        else:
            get_capability.assert_not_called()

    def test_ppu_configs_are_independent(self):
        tree = ast.parse(Path(self.grouped.__file__).read_text())
        assignment = next(
            node
            for node in tree.body
            if isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id == "_PPU_CONFIGS"
                for target in node.targets
            )
        )
        self.assertNotIn(
            "_NV_CONFIGS",
            {node.id for node in ast.walk(assignment) if isinstance(node, ast.Name)},
        )
        namespace = {"Config": self.grouped.Config}
        exec(
            compile(
                ast.Module(body=[assignment], type_ignores=[]),
                "<ppu_configs>",
                "exec",
            ),
            namespace,
        )
        configs = namespace["_PPU_CONFIGS"]
        actual = [
            (
                c.kwargs["BLOCK_M"],
                c.kwargs["BLOCK_N"],
                c.num_stages,
                c.num_warps,
                c.kwargs["BLOCK_K"],
                c.kwargs["CTAS_PER_SM"],
            )
            for c in configs
        ]
        expected = [
            (m, n, stages, warps, k, ctas)
            for m in [16, 32, 64, 128]
            for n in [64, 128, 256]
            for stages in [3, 4]
            for warps in [4, 8]
            for k in [32, 64, 128, 256]
            for ctas in [1, 2, 4]
        ]
        self.assertEqual(len(actual), 576)
        self.assertEqual(len(set(actual)), 576)
        self.assertEqual(actual, expected)
        self.assertEqual(configs, self.grouped._PPU_CONFIGS)
        for c in configs:
            self.assertEqual(c.kwargs["NUM_CONSUMER_GROUPS"], 1)
            self.assertEqual(
                set(c.kwargs),
                {"BLOCK_M", "BLOCK_N", "BLOCK_K", "NUM_CONSUMER_GROUPS", "CTAS_PER_SM"},
            )

    def test_capability_gate_isolation(self):
        tree = ast.parse(Path(self.grouped.__file__).read_text())
        function = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef)
            and node.name == "can_use_triton_kernel"
        )
        branch = next(
            node
            for node in function.body
            if isinstance(node, ast.If)
            and isinstance(node.test, ast.Call)
            and isinstance(node.test.func, ast.Name)
            and node.test.func.id == "is_ppu_sm89"
        )
        expected = ast.parse(
            "torch.cuda.is_available() "
            "and torch.cuda.get_device_capability() >= (9, 0) "
            "and not torch.version.hip",
            mode="eval",
        ).body
        # The else branch must be exactly the original upstream gate.
        self.assertEqual(len(branch.orelse), 1)
        generic = branch.orelse[0]
        self.assertIsInstance(generic, ast.If)
        self.assertIsInstance(generic.test, ast.UnaryOp)
        self.assertIsInstance(generic.test.op, ast.Not)
        self.assertEqual(ast.dump(generic.test.operand), ast.dump(expected))
        self.assertEqual(len(generic.body), 1)
        self.assertIsInstance(generic.body[0], ast.Return)
        self.assertEqual(ast.dump(generic.body[0].value), ast.dump(ast.Constant(False)))
        self.assertEqual(generic.orelse, [])
        self.assertNotIn(
            "supported_arch",
            {node.id for node in ast.walk(function) if isinstance(node, ast.Name)},
        )

    @parametrize("ppu_version", [None, "13.0"])
    @parametrize("capability", [(7, 5), (8, 0), (8, 6), (8, 9), (9, 0), (10, 0)])
    @parametrize("available", [False, True])
    def test_capability_gate(self, ppu_version, capability, available):
        device = torch.device("cuda:1")
        mat_a = Mock()
        mat_b = Mock()
        mat_a.get_device.return_value = device
        mat_a.get_size.return_value = [17, 128]
        mat_b.get_size.return_value = [128, 65]
        with (
            patch.object(torch.version, "ppu", ppu_version, create=True),
            patch.object(torch.version, "hip", None),
            patch.object(torch.cuda, "is_available", return_value=available),
            patch.object(
                torch.cuda, "get_device_capability", return_value=capability
            ) as get_capability,
            patch.object(self.grouped, "has_triton", return_value=True),
        ):
            actual = self.grouped.can_use_triton_kernel(
                mat_a, mat_b, object(), None, None
            )
        self.assertEqual(
            actual,
            available
            and (capability >= (9, 0) or (bool(ppu_version) and capability == (8, 9))),
        )
        if not available:
            get_capability.assert_not_called()
        else:
            expected_calls = [call(device)] if ppu_version else []
            if not ppu_version or capability != (8, 9):
                expected_calls.append(call())
            self.assertListEqual(list(get_capability.call_args_list), expected_calls)

    @parametrize("ppu_version", [None, "13.0"])
    @parametrize("default_capability", [(8, 0), (9, 0)])
    def test_capability_gate_device_scope(self, ppu_version, default_capability):
        device = torch.device("cuda:1")
        mat_a, mat_b = Mock(), Mock()
        mat_a.get_device.return_value = device
        mat_a.get_size.return_value = [17, 128]
        mat_b.get_size.return_value = [128, 65]
        with (
            patch.object(torch.version, "ppu", ppu_version, create=True),
            patch.object(torch.version, "hip", None),
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(
                torch.cuda,
                "get_device_capability",
                side_effect=lambda target=None: (
                    (8, 9) if target == device else default_capability
                ),
            ) as get_capability,
            patch.object(self.grouped, "has_triton", return_value=True),
        ):
            actual = self.grouped.can_use_triton_kernel(
                mat_a, mat_b, object(), None, None
            )
        self.assertEqual(actual, bool(ppu_version) or default_capability >= (9, 0))
        self.assertListEqual(
            list(get_capability.call_args_list),
            [call(device)] if ppu_version else [call()],
        )

    @parametrize("ppu_version", [None, "13.0"])
    @parametrize("available", [False, True])
    def test_ppu_cpu_capability_gate(self, ppu_version, available):
        mat_a, mat_b = Mock(), Mock()
        mat_a.get_device.return_value = torch.device("cpu")
        with (
            patch.object(torch.version, "ppu", ppu_version, create=True),
            patch.object(torch.version, "hip", None),
            patch.object(torch.cuda, "is_available", return_value=available),
            patch.object(torch.cuda, "get_device_capability") as get_capability,
        ):
            self.assertFalse(
                self.grouped.can_use_triton_kernel(mat_a, mat_b, object(), None, None)
            )
        get_capability.assert_not_called()

    @parametrize("ppu_version", [None, "13.0"])
    @parametrize("hip_version", [None, "6.0"])
    @parametrize("capability", [(8, 9), (9, 0)])
    @parametrize("triton_available", [False, True])
    def test_backend_gate(self, ppu_version, hip_version, capability, triton_available):
        mat_a, mat_b = Mock(), Mock()
        mat_a.get_device.return_value = torch.device("cuda:1")
        mat_a.get_size.return_value = [17, 128]
        mat_b.get_size.return_value = [128, 65]
        with (
            patch.object(torch.version, "ppu", ppu_version, create=True),
            patch.object(torch.version, "hip", hip_version),
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "get_device_capability", return_value=capability),
            patch.object(self.grouped, "has_triton", return_value=triton_available),
        ):
            actual = self.grouped.can_use_triton_kernel(
                mat_a, mat_b, object(), None, None
            )
        self.assertEqual(
            actual,
            triton_available
            and (
                (bool(ppu_version) and capability == (8, 9))
                or (hip_version is None and capability >= (9, 0))
            ),
        )

    @parametrize("ppu_version", [None, "13.0"])
    @parametrize("capability", [(8, 9), (9, 0)])
    @parametrize("use_tma_load", [False, True])
    @parametrize("ctas_per_sm", [None, 4])
    @parametrize("scaled", [False, True])
    def test_choice_isolation(
        self, ppu_version, capability, use_tma_load, ctas_per_sm, scaled
    ):
        source = ast.parse(Path(self.grouped.__file__).read_text())
        function = next(
            node
            for node in source.body
            if isinstance(node, ast.FunctionDef)
            and node.name == "_tuned_grouped_mm_common"
        )
        branch = next(
            node
            for node in ast.walk(function)
            if isinstance(node, ast.If)
            and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Call)
            and isinstance(node.body[0].value.func, ast.Name)
            and node.body[0].value.func.id == "_append_ppu_grouped_mm_choices"
        )
        config_kwargs = {"BLOCK_M": 16, "BLOCK_N": 64, "BLOCK_K": 64}
        if ctas_per_sm is not None:
            config_kwargs["CTAS_PER_SM"] = ctas_per_sm
        cfg = self.grouped.Config(dict(config_kwargs), num_stages=3, num_warps=4)
        mat_a, kernel_template = Mock(), Mock()
        mat_a.dtype = torch.bfloat16
        device = torch.device("cuda:1")
        mat_a.get_device.return_value = device
        kwargs = {"USE_TMA_LOAD": use_tma_load, "SCALED": scaled}
        aten_choice = object()
        namespace = {
            **self.grouped.__dict__,
            "choices": [aten_choice],
            "aten_choice": aten_choice,
            "scaled": scaled,
            "kernel_template": kernel_template,
            "input_nodes": [mat_a],
            "layout": object(),
            "mat_a": mat_a,
            "g": 2,
            "m": 128,
            "kwargs": dict(kwargs),
        }
        with (
            patch.object(torch.version, "ppu", ppu_version, create=True),
            patch.object(torch.version, "hip", None),
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "get_device_capability", return_value=capability),
            patch.object(
                self.grouped, "grouped_mm_configs", return_value=[cfg]
            ) as nv_configs,
            patch.object(
                self.grouped, "grouped_mm_ppu_configs", return_value=[cfg]
            ) as ppu_configs,
            patch.object(
                self.grouped, "early_config_prune", return_value=[cfg]
            ) as prune,
        ):
            namespace.update(grouped_mm_configs=nv_configs, early_config_prune=prune)
            exec(
                compile(
                    ast.Module(body=[branch], type_ignores=[]),
                    "<choice_branch>",
                    "exec",
                ),
                namespace,
            )
        kernel_template.maybe_append_choice.assert_called_once()
        actual = kernel_template.maybe_append_choice.call_args.kwargs
        if ppu_version and capability == (8, 9):
            nv_configs.assert_not_called()
            expected_tma = use_tma_load and capability >= (9, 0)
            ppu_configs.assert_called_once_with(device, expected_tma)
            self.assertIs(actual["IS_PPU"], True)
            self.assertEqual(actual["CTAS_PER_SM"], ctas_per_sm or 1)
            self.assertEqual(actual["USE_TMA_LOAD"], expected_tma)
        else:
            ppu_configs.assert_not_called()
            nv_configs.assert_called_once_with()
            self.assertNotIn("IS_PPU", actual)
            self.assertEqual(actual["USE_TMA_LOAD"], use_tma_load)
            for key, value in config_kwargs.items():
                self.assertEqual(actual[key], value)
            if ctas_per_sm is None:
                self.assertNotIn("CTAS_PER_SM", actual)
        self.assertEqual(cfg.kwargs, config_kwargs)
        self.assertEqual(namespace["kwargs"], kwargs)
        self.assertEqual(
            namespace["choices"],
            [] if ppu_version and scaled and capability == (8, 9) else [aten_choice],
        )

    @parametrize("ppu_version", [None, "13.0"])
    @parametrize("a_is_2d,b_is_2d", [(True, False), (False, True), (True, True)])
    @parametrize("end,groups", [(0, 6), (1, 6), (6, 6), (17, 6), (31, 8), (32, 1)])
    @parametrize("alignment", [8, 16])
    def test_create_offsets(
        self, ppu_version, a_is_2d, b_is_2d, end, groups, alignment
    ):
        box = Mock()
        box.get_size.return_value = [groups]
        box.get_dtype.return_value = torch.int32
        box.get_device.return_value = torch.device("cpu")
        graph = SimpleNamespace(
            sizevars=SimpleNamespace(optimization_hint=lambda value: value)
        )
        with (
            patch.object(self.grouped, "is_ppu_sm89", return_value=bool(ppu_version)),
            self.grouped.V.set_graph_handler(graph),
        ):
            actual = self.grouped.create_offsets(
                box, a_is_2d, b_is_2d, end, end, end, alignment
            )
        self.assertEqual(actual.dtype, torch.int32)
        self.assertEqual(actual.device, torch.device("cpu"))
        self.assertEqual(actual.shape, (groups,))
        self.assertEqual(actual[-1].item(), end)
        self.assertEqual(
            actual[:-1] % alignment, torch.zeros(groups - 1, dtype=torch.int32)
        )
        if ppu_version:
            self.assertTrue((actual >= 0).all().item())
            self.assertTrue((actual <= end).all().item())
            self.assertTrue((actual[1:] >= actual[:-1]).all().item())
        else:
            expected = torch.arange(1, groups + 1, dtype=torch.float32) * (end / groups)
            expected[:-1] = (expected[:-1] / alignment).round() * alignment
            expected[-1] = end
            self.assertEqual(actual, expected.to(torch.int32))

    @parametrize("ppu_version", [None, "13.0"])
    @parametrize("a_is_2d,b_is_2d", [(True, False), (False, True), (True, True)])
    @parametrize("end", [2**24 - 1, 2**24 + 3, 2**24 + 7, 2**31 - 1])
    @parametrize("groups", [1, 6])
    @parametrize("alignment", [8, 16])
    def test_create_offsets_large(
        self, ppu_version, a_is_2d, b_is_2d, end, groups, alignment
    ):
        box = Mock()
        box.get_size.return_value = [groups]
        box.get_dtype.return_value = torch.int32
        box.get_device.return_value = torch.device("cpu")
        graph = SimpleNamespace(
            sizevars=SimpleNamespace(optimization_hint=lambda value: value)
        )
        with (
            patch.object(self.grouped, "is_ppu_sm89", return_value=bool(ppu_version)),
            self.grouped.V.set_graph_handler(graph),
        ):
            actual = self.grouped.create_offsets(
                box, a_is_2d, b_is_2d, end, end, end, alignment
            )
        self.assertEqual(actual.dtype, torch.int32)
        self.assertEqual(actual.device, torch.device("cpu"))
        self.assertEqual(actual.shape, (groups,))
        if ppu_version:
            self.assertEqual(actual[-1].item(), end)
            self.assertTrue((actual >= 0).all().item())
            self.assertTrue((actual <= end).all().item())
            self.assertTrue((actual[1:] >= actual[:-1]).all().item())
            self.assertEqual(
                actual[:-1] % alignment, torch.zeros(groups - 1, dtype=torch.int32)
            )
            self.assertTrue(
                (actual[:-1] <= (end // alignment) * alignment).all().item()
            )
        else:
            expected = torch.arange(1, groups + 1, dtype=torch.float32) * (end / groups)
            expected[:-1] = (expected[:-1] / alignment).round() * alignment
            expected[-1] = end
            self.assertEqual(actual, expected.to(torch.int32))

    def test_create_offsets_zero_groups(self):
        box = Mock()
        box.get_size.return_value = [0]
        box.get_dtype.return_value = torch.int32
        box.get_device.return_value = torch.device("cpu")
        graph = SimpleNamespace(
            sizevars=SimpleNamespace(optimization_hint=lambda value: value)
        )
        with (
            patch.object(self.grouped, "is_ppu_sm89", return_value=True),
            self.grouped.V.set_graph_handler(graph),
        ):
            actual = self.grouped.create_offsets(box, True, False, 6, 32, 64, 8)
        self.assertEqual(actual, torch.empty(0, dtype=torch.int32))

    def test_disable_flag_definition(self):
        tree = ast.parse(Path(self.grouped.__file__).read_text())
        assignment = next(
            node
            for node in tree.body
            if isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name)
                and target.id == "_PPU_GROUPED_MM_OPT_DISABLED"
                for target in node.targets
            )
        )
        expected = ast.parse(
            'os.environ.get("PYTORCH_DISABLE_PPU_GROUPED_MM_OPT") == "1"',
            mode="eval",
        ).body
        self.assertEqual(ast.dump(assignment.value), ast.dump(expected))

    @parametrize("disabled", [False, True])
    @parametrize("ppu_version", [None, "13.0"])
    @parametrize("capability", [(8, 9), (9, 0)])
    def test_disable_flag_capability_gate(self, disabled, ppu_version, capability):
        mat_a, mat_b = Mock(), Mock()
        mat_a.get_device.return_value = torch.device("cuda:1")
        mat_a.get_size.return_value = [17, 128]
        mat_b.get_size.return_value = [128, 65]
        with (
            patch.object(self.grouped, "_PPU_GROUPED_MM_OPT_DISABLED", disabled),
            patch.object(torch.version, "ppu", ppu_version, create=True),
            patch.object(torch.version, "hip", None),
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "get_device_capability", return_value=capability),
            patch.object(self.grouped, "has_triton", return_value=True),
        ):
            actual = self.grouped.can_use_triton_kernel(
                mat_a, mat_b, object(), None, None
            )
        self.assertEqual(
            actual,
            capability >= (9, 0)
            or (bool(ppu_version) and capability == (8, 9) and not disabled),
        )

    @parametrize("disabled", [False, True])
    def test_disable_flag_create_offsets(self, disabled):
        box = Mock()
        box.get_size.return_value = [6]
        box.get_dtype.return_value = torch.int32
        box.get_device.return_value = torch.device("cpu")
        graph = SimpleNamespace(
            sizevars=SimpleNamespace(optimization_hint=lambda value: value)
        )
        with (
            patch.object(self.grouped, "_PPU_GROUPED_MM_OPT_DISABLED", disabled),
            patch.object(self.grouped, "is_ppu_sm89", return_value=True),
            self.grouped.V.set_graph_handler(graph),
        ):
            actual = self.grouped.create_offsets(box, True, False, 6, 32, 64, 8)
        if disabled:
            # Pre-optimization generic generation, checked on CPU only.
            expected = torch.tensor([0, 0, 0, 0, 8, 6], dtype=torch.int32)
        else:
            expected = torch.tensor([0, 0, 0, 0, 0, 6], dtype=torch.int32)
        self.assertEqual(actual, expected)

    @parametrize("scaled", [False, True])
    @parametrize("empty", [False, True])
    @parametrize("groups", [0, 2])
    def test_disable_flag_empty_output_isolation(self, scaled, empty, groups):
        device = torch.device("cuda")
        m, n, k = (0 if empty else 16), 32, 64
        layout = SimpleNamespace(
            size=[m, n], stride=[n, 1], dtype=torch.bfloat16, device=device
        )
        mat_a, mat_b, offs = Mock(), Mock(), Mock()
        mat_a.get_device.return_value = device
        mat_a.dtype = torch.float8_e4m3fn if scaled else torch.bfloat16
        offs.layout.size = [groups]
        graph = SimpleNamespace(
            sizevars=SimpleNamespace(
                check_equals=lambda left, right: left,
                check_equals_and_simplify=lambda left, right: left,
                statically_known_equals=lambda left, right: left == right,
            )
        )
        extern = Mock()
        aten_choice = extern.bind.return_value
        selected = object()
        with (
            patch.object(self.grouped, "_PPU_GROUPED_MM_OPT_DISABLED", True),
            patch.object(torch.version, "ppu", "13.0", create=True),
            patch.object(torch.version, "hip", None),
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "get_device_capability", return_value=(8, 9)),
            self.grouped.V.set_graph_handler(graph),
            patch.object(
                self.grouped,
                "grouped_mm_args",
                return_value=([m, k], [groups, k, n], layout, mat_a, mat_b, offs),
            ),
            patch.object(self.grouped, "check_supported_striding"),
            patch.object(self.grouped, "realize_inputs", side_effect=lambda node: node),
            patch.object(self.grouped, "use_aten_gemm_kernels", return_value=True),
            patch.object(self.grouped, "use_triton_template", return_value=False),
            patch.object(
                self.grouped, "use_blackwell_cutedsl_grouped_mm", return_value=False
            ),
            patch.object(
                self.grouped, "use_nv_universal_gemm_template", return_value=False
            ),
            patch.object(
                self.grouped, "autotune_select_algorithm", return_value=(selected, None)
            ) as select,
            patch.object(self.grouped, "empty_strided") as allocate,
        ):
            actual = self.grouped._tuned_grouped_mm_common(
                "operator",
                "algorithm",
                extern,
                Mock(),
                mat_a,
                mat_b,
                scale_a=Mock() if scaled else None,
                scale_b=Mock() if scaled else None,
                offs=offs,
            )
        # With the optimization disabled, no sm89 shortcut may fire.
        self.assertIs(actual, selected)
        select.assert_called_once()
        allocate.assert_not_called()
        aten_choice.output_node.assert_not_called()

    @parametrize("ppu_version", [None, "13.0"])
    @parametrize("capability", [(8, 0), (8, 9), (9, 0)])
    @parametrize("device_type", ["cpu", "cuda"])
    @parametrize("scaled", [False, True])
    @parametrize("empty", [False, True])
    @parametrize("groups", [0, 2])
    def test_empty_output_isolation(
        self, ppu_version, capability, device_type, scaled, empty, groups
    ):
        device = torch.device(device_type)
        m, n, k = (0 if empty else 16), 32, 64
        layout = SimpleNamespace(
            size=[m, n], stride=[n, 1], dtype=torch.bfloat16, device=device
        )
        mat_a, mat_b, offs = Mock(), Mock(), Mock()
        mat_a.get_device.return_value = device
        mat_a.dtype = torch.float8_e4m3fn if scaled else torch.bfloat16
        offs.layout.size = [groups]
        graph = SimpleNamespace(
            sizevars=SimpleNamespace(
                check_equals=lambda left, right: left,
                check_equals_and_simplify=lambda left, right: left,
                statically_known_equals=lambda left, right: left == right,
            )
        )
        extern = Mock()
        aten_choice = extern.bind.return_value
        selected, allocated = object(), object()
        with (
            patch.object(torch.version, "ppu", ppu_version, create=True),
            patch.object(torch.version, "hip", None),
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(
                torch.cuda, "get_device_capability", return_value=capability
            ) as get_capability,
            self.grouped.V.set_graph_handler(graph),
            patch.object(
                self.grouped,
                "grouped_mm_args",
                return_value=([m, k], [groups, k, n], layout, mat_a, mat_b, offs),
            ),
            patch.object(self.grouped, "check_supported_striding"),
            patch.object(self.grouped, "realize_inputs", side_effect=lambda node: node),
            patch.object(self.grouped, "use_aten_gemm_kernels", return_value=True),
            patch.object(self.grouped, "use_triton_template", return_value=False),
            patch.object(
                self.grouped, "use_blackwell_cutedsl_grouped_mm", return_value=False
            ),
            patch.object(
                self.grouped, "use_nv_universal_gemm_template", return_value=False
            ),
            patch.object(
                self.grouped, "autotune_select_algorithm", return_value=(selected, None)
            ) as select,
            patch.object(
                self.grouped, "empty_strided", return_value=allocated
            ) as allocate,
        ):
            actual = self.grouped._tuned_grouped_mm_common(
                "operator",
                "algorithm",
                extern,
                Mock(),
                mat_a,
                mat_b,
                scale_a=Mock() if scaled else None,
                scale_b=Mock() if scaled else None,
                offs=offs,
            )
        is_sm89 = bool(ppu_version) and device_type == "cuda" and capability == (8, 9)
        shortcut = scaled and empty and is_sm89
        if shortcut:
            self.assertIs(actual, allocated)
            allocate.assert_called_once_with(
                layout.size, layout.stride, dtype=layout.dtype, device=layout.device
            )
            select.assert_not_called()
            aten_choice.output_node.assert_not_called()
        elif is_sm89 and groups == 0:
            self.assertIs(actual, aten_choice.output_node.return_value)
            aten_choice.output_node.assert_called_once()
            allocate.assert_not_called()
            select.assert_not_called()
        else:
            self.assertIs(actual, selected)
            allocate.assert_not_called()
            select.assert_called_once()
        expected_queries = int(bool(ppu_version) and device_type == "cuda")
        self.assertEqual(get_capability.call_count, expected_queries)
        for args, kwargs in get_capability.call_args_list:
            self.assertEqual(args, (device,))
            self.assertEqual(kwargs, {})

    @parametrize("scale_dtype", [torch.float32, torch.float8_e8m0fnu])
    def test_scaled_grouped_type_gate(self, scale_dtype):
        from torch._inductor.lowering import unsupported_input_tensor

        scale = torch.empty(16, dtype=scale_dtype)
        grouped_node = SimpleNamespace(target=torch.ops.aten._scaled_grouped_mm.default)
        self.assertEqual(
            unsupported_input_tensor(scale, grouped_node),
            scale_dtype == torch.float8_e8m0fnu,
        )
        mm_node = SimpleNamespace(target=torch.ops.aten._scaled_mm.default)
        self.assertFalse(unsupported_input_tensor(scale, mm_node))

    @parametrize("is_ppu", [None, False, True])
    @parametrize(
        "a_is_2d,b_is_2d",
        [(False, False), (False, True), (True, False), (True, True)],
    )
    @parametrize("scaled", [False, True])
    @parametrize("use_tma_load", [False, True])
    def test_template_branches(self, is_ppu, a_is_2d, b_is_2d, scaled, use_tma_load):
        import jinja2

        source = (
            Path(__file__).resolve().parents[2]
            / "torch/_inductor/kernel/templates/triton_mm_grouped.py.jinja"
        ).read_text()
        template = jinja2.Environment(undefined=jinja2.StrictUndefined).from_string(
            source
        )
        text = template.render(
            **({"IS_PPU": is_ppu} if is_ppu is not None else {}),
            A_IS_2D=a_is_2d,
            B_IS_2D=b_is_2d,
            A_IS_K_MAJOR=True,
            B_IS_K_MAJOR=True,
            SCALED=scaled,
            USE_FAST_ACCUM=False,
            USE_TMA_LOAD=use_tma_load,
            USE_EXPERIMENTAL_MAKE_TENSOR_DESCRIPTOR=False,
            size=lambda name, dim: 128,
            stride=lambda name, dim: 1,
            def_kernel=lambda *args: "def kernel():",
            store_output=lambda *args, **kwargs: "pass",
        )
        ast.parse(text)
        if scaled:
            self.assertIn("accumulator.to(tl.float32) * scale_a * scale_b", text)
            self.assertNotIn("dot_scaled", text)
            if a_is_2d and not b_is_2d:
                self.assertIn("m_scale_start_offset = m_start_offset", text)
            elif not a_is_2d and b_is_2d:
                self.assertIn("n_scale_start_offset = n_start_offset", text)
            else:
                self.assertIn("m_scale_start_offset = g * M", text)
                self.assertIn("n_scale_start_offset = g * N", text)
        self.assertNotIn("EVEN_K", text)
        self.assertNotIn("offs_k0", text)
        if is_ppu:
            self.assertIn("tidx += NUM_SMS * CTAS_PER_SM", text)
        else:
            self.assertIn("tidx += NUM_SMS\n", text)
            self.assertNotIn("CTAS_PER_SM", text)
        if not use_tma_load:
            self.assertIn("offs_k = block_offs_k + k_start_offset", text)
            self.assertIn(
                "a_mask = (offs_am[:, None] < m_size) & (block_offs_k[None, :] < k_size)",
                text,
            )
            self.assertIn(
                "b_mask = (offs_bn[:, None] < n_size) & (block_offs_k[None, :] < k_size)",
                text,
            )
            self.assertIn("a_ptrs += BLOCK_K\n", text)
            self.assertIn("b_ptrs += BLOCK_K\n", text)


@unittest.skipIf(
    not (getattr(torch.version, "ppu", None) and TEST_CUDA and has_triton()),
    "Requires PPU and Triton",
)
class TestGroupedMMPPU(InductorTestCase):
    def check_compiled(
        self, a, b, offs, expected, ctas_per_sm, block_m=16, block_n=64, scales=None
    ):
        import torch._inductor.lowering
        from torch._inductor import config
        from torch._inductor.codecache import PyCodeCache
        from torch._inductor.kernel.mm_grouped import Config
        from torch._inductor.utils import get_num_sms, is_ppu_sm89, run_and_get_code

        if not is_ppu_sm89(a.device):
            self.skipTest("Requires PPU SM89")
        cfg = Config(
            {
                "BLOCK_M": block_m,
                "BLOCK_N": block_n,
                "BLOCK_K": 32,
                "NUM_CONSUMER_GROUPS": 1,
                "CTAS_PER_SM": ctas_per_sm,
            },
            num_stages=3,
            num_warps=4,
        )
        torch._dynamo.reset()
        compiled = torch.compile(
            torch._scaled_grouped_mm if scales is not None else F.grouped_mm,
            fullgraph=True,
            dynamic=False,
            options={
                "max_autotune_gemm": True,
                "max_autotune_gemm_backends": "TRITON",
                "triton.cudagraphs": False,
            },
        )
        inputs = [a, b]
        op_kwargs = {"offs": offs}
        if scales is not None:
            inputs.extend(scales)
            op_kwargs["out_dtype"] = torch.bfloat16
        with (
            config.patch(force_disable_caches=True),
            patch(
                "torch._inductor.kernel.mm_grouped.grouped_mm_ppu_configs",
                return_value=[cfg],
            ),
        ):
            actual, code = run_and_get_code(compiled, *inputs, **op_kwargs)
        text = "\n".join(code)
        self.assertIn("triton_tem_fused", text)
        self.assertRegex(text, rf"CTAS_PER_SM\s*:\s*tl.constexpr\s*=\s*{ctas_per_sm}\b")
        self.assertNotIn("EVEN_K", text)
        self.assertNotIn("offs_k0", text)
        self.assertIn("offs_k = block_offs_k + k_start_offset", text)
        self.assertIn(
            "a_mask = (offs_am[:, None] < m_size) & (block_offs_k[None, :] < k_size)",
            text,
        )
        self.assertIn(
            "b_mask = (offs_bn[:, None] < n_size) & (block_offs_k[None, :] < k_size)",
            text,
        )
        self.assertIn(f", {get_num_sms() * ctas_per_sm}, 1, 1, stream=", text)
        self.assertIn("tidx += NUM_SMS * CTAS_PER_SM", text)
        if offs is not None:
            inputs.append(offs)
        direct = PyCodeCache.load(text).call(inputs)[0]
        if scales is not None:
            self.assertIn("accumulator.to(tl.float32) * scale_a * scale_b", text)
            self.assertNotIn("make_tensor_descriptor", text)
            self.assertNotIn("torch.ops.aten._scaled_grouped_mm.default(", text)
            self.assertTrue(actual.isfinite().all().item())
            self.assertEqual(actual, expected, atol=0.03, rtol=0.03)
        else:
            self.assertEqual(actual, expected, atol=0.125, rtol=0.01)
        self.assertEqual(direct, actual, atol=0, rtol=0)
        return actual

    def check_autotuned(self, a, b, offs, expected, scales=None, full_configs=False):
        from torch._inductor import config
        from torch._inductor.kernel import mm_grouped
        from torch._inductor.select_algorithm import ExternKernelCaller
        from torch._inductor.utils import run_and_get_code

        if not mm_grouped.is_ppu_sm89(a.device):
            self.skipTest("Requires PPU SM89")
        configs = [
            mm_grouped.Config(
                {
                    "BLOCK_M": 16,
                    "BLOCK_N": 64,
                    "BLOCK_K": 32,
                    "NUM_CONSUMER_GROUPS": 1,
                    "CTAS_PER_SM": cta,
                },
                num_stages=3,
                num_warps=4,
            )
            for cta in [1, 2, 4]
        ]
        torch._dynamo.reset()
        compiled = torch.compile(
            torch._scaled_grouped_mm if scales is not None else F.grouped_mm,
            fullgraph=True,
            dynamic=False,
        )
        inputs = [a, b]
        op_kwargs = {"offs": offs}
        if scales is not None:
            inputs.extend(scales)
            op_kwargs["out_dtype"] = torch.bfloat16
        configs_patch = (
            patch.object(
                mm_grouped,
                "grouped_mm_ppu_configs",
                wraps=mm_grouped.grouped_mm_ppu_configs,
            )
            if full_configs
            else patch.object(
                mm_grouped, "grouped_mm_ppu_configs", return_value=configs
            )
        )
        with (
            config.patch(
                {
                    "force_disable_caches": True,
                    "max_autotune_gemm": True,
                    "max_autotune_gemm_backends": "ATEN,TRITON",
                    "triton.cudagraphs": False,
                }
            ),
            configs_patch,
            patch.object(
                mm_grouped,
                "autotune_select_algorithm",
                wraps=mm_grouped.autotune_select_algorithm,
            ) as select,
            patch.object(
                mm_grouped, "create_offsets", wraps=mm_grouped.create_offsets
            ) as generate,
        ):
            actual, code = run_and_get_code(compiled, *inputs, **op_kwargs)
        select.assert_called_once()
        choices = select.call_args.args[1]
        self.assertGreaterEqual(len(choices), 2)
        externs = [
            choice for choice in choices if isinstance(choice, ExternKernelCaller)
        ]
        self.assertEqual(len(externs), 0 if scales is not None else 1)
        if offs is not None:
            self.assertGreater(generate.call_count, 0)
        text = "\n".join(code)
        if scales is not None:
            self.assertIn("triton_tem_fused", text)
            self.assertNotIn("torch.ops.aten._scaled_grouped_mm.default(", text)
            self.assertEqual(actual, expected, atol=0.03, rtol=0.03)
        else:
            self.assertEqual(actual, expected, atol=0.125, rtol=0.01)
        return actual

    @onlyCUDA
    @parametrize("ctas_per_sm", [1, 2, 4])
    @parametrize("layout", ["ragged_m", "ragged_n", "ragged_k", "batched"])
    @parametrize("mixed_backend", [False, True])
    @dtypes(torch.float8_e4m3fn)
    def test_scaled_rowwise(self, device, dtype, ctas_per_sm, layout, mixed_backend):
        from torch._inductor.utils import is_triton_fp8_dtype_supported

        if not is_triton_fp8_dtype_supported(dtype, torch.device(device)):
            self.skipTest("Triton does not support this FP8 dtype")
        g, m, n, k = 3, 32, 64, 128
        if layout == "ragged_m":
            a_shape, b_shape = (64, k), (g, n, k)
            ends = [16, 16, 64]
            sa_shape, sb_shape = (64,), (g, n)
        elif layout == "ragged_n":
            a_shape, b_shape = (g, m, k), (64, k)
            ends = [16, 16, 64]
            sa_shape, sb_shape = (g, m), (64,)
        elif layout == "ragged_k":
            a_shape, b_shape = (m, k), (n, k)
            ends = [48, 48, k]
            sa_shape, sb_shape = (g * m,), (g * n,)
        else:
            a_shape, b_shape = (g, m, k), (g, n, k)
            ends = None
            sa_shape, sb_shape = (g, m), (g, n)
        a = (torch.randn(a_shape, device=device) * 2).to(dtype)
        b = (torch.randn(b_shape, device=device) * 2).to(dtype).transpose(-2, -1)
        sa = torch.rand(sa_shape, device=device) * 0.25 + 0.01
        sb = torch.rand(sb_shape, device=device) * 0.25 + 0.01
        offs = (
            torch.tensor(ends, device=device, dtype=torch.int32)
            if ends is not None
            else None
        )
        a_ref, b_ref = a.cpu().double(), b.cpu().double()
        sa_ref, sb_ref = sa.cpu().double(), sb.cpu().double()
        if layout == "ragged_k":
            sa_ref, sb_ref = sa_ref.view(g, m), sb_ref.view(g, n)
        ref = []
        start = 0
        for group in range(g):
            end = ends[group] if ends is not None else None
            if layout == "ragged_m":
                value = a_ref[start:end] @ b_ref[group]
                value *= sa_ref[start:end, None] * sb_ref[group, None, :]
            elif layout == "ragged_n":
                value = a_ref[group] @ b_ref[:, start:end]
                value *= sa_ref[group, :, None] * sb_ref[None, start:end]
            elif layout == "ragged_k":
                value = a_ref[:, start:end] @ b_ref[start:end]
                value *= sa_ref[group, :, None] * sb_ref[group, None, :]
            else:
                value = a_ref[group] @ b_ref[group]
                value *= sa_ref[group, :, None] * sb_ref[group, None, :]
            ref.append(value)
            start = end
        if layout == "ragged_m":
            expected = torch.cat(ref)
        elif layout == "ragged_n":
            expected = torch.cat(ref, dim=1)
        else:
            expected = torch.stack(ref)
        expected = expected.to(device=device, dtype=torch.bfloat16)
        if mixed_backend:
            self.check_autotuned(a, b, offs, expected, scales=(sa, sb))
        else:
            self.check_compiled(a, b, offs, expected, ctas_per_sm, scales=(sa, sb))

    @onlyCUDA
    @parametrize("layout", ["ragged_m", "ragged_n", "ragged_k"])
    @dtypes(torch.bfloat16)
    def test_small_ragged_autotune(self, device, dtype, layout):
        groups, m, n, k = 6, 16, 32, 64
        if layout == "ragged_m":
            m = groups
            a = torch.randn(m, k, device=device, dtype=dtype)
            b = torch.randn(groups, n, k, device=device, dtype=dtype).transpose(-2, -1)
        elif layout == "ragged_n":
            n = groups
            a = torch.randn(groups, m, k, device=device, dtype=dtype)
            b = torch.randn(n, k, device=device, dtype=dtype).t()
        else:
            k = groups
            a = torch.randn(m, 8, device=device, dtype=dtype)[:, :k]
            b = torch.randn(n, 8, device=device, dtype=dtype)[:, :k].t()
        offs = torch.arange(1, groups + 1, device=device, dtype=torch.int32)
        a_ref, b_ref = a.cpu().double(), b.cpu().double()
        ref = []
        for group in range(groups):
            if layout == "ragged_m":
                ref.append(a_ref[group : group + 1] @ b_ref[group])
            elif layout == "ragged_n":
                ref.append(a_ref[group] @ b_ref[:, group : group + 1])
            else:
                ref.append(a_ref[:, group : group + 1] @ b_ref[group : group + 1])
        expected = (
            torch.cat(ref, dim=1 if layout == "ragged_n" else 0)
            if layout != "ragged_k"
            else torch.stack(ref)
        ).to(device=device, dtype=dtype)
        self.check_autotuned(a, b, offs, expected, full_configs=layout == "ragged_m")

    @onlyCUDA
    @parametrize("backends", ["ATEN,TRITON", "TRITON", "ATEN"])
    @parametrize("layout", ["ragged_m", "ragged_n", "ragged_k", "batched"])
    @parametrize("empty_dim", ["groups", "m", "n"])
    @dtypes(torch.float8_e4m3fn)
    def test_scaled_empty(self, device, dtype, backends, layout, empty_dim):
        from torch._inductor import config
        from torch._inductor.utils import is_ppu_sm89, run_and_get_code

        if not is_ppu_sm89(torch.device(device)):
            self.skipTest("Requires PPU SM89")
        torch._dynamo.reset()
        g, m, n, k = 2, 16, 32, 64
        if empty_dim == "groups":
            g = 0
        elif empty_dim == "m":
            m = 0
        else:
            n = 0
        if layout == "ragged_m":
            m = 0 if g == 0 else m
            a_shape, b_shape = (m, k), (g, n, k)
            sa_shape, sb_shape = (m,), (g, n)
            out_shape, out_stride = (m, n), (n, 1)
            end = m
        elif layout == "ragged_n":
            n = 0 if g == 0 else n
            a_shape, b_shape = (g, m, k), (n, k)
            sa_shape, sb_shape = (g, m), (n,)
            out_shape, out_stride = (m, n), (n, 1)
            end = n
        elif layout == "ragged_k":
            a_shape, b_shape = (m, k), (n, k)
            sa_shape, sb_shape = (g * m,), (g * n,)
            out_shape, out_stride = (g, m, n), (m * n, n, 1)
            end = k
        else:
            a_shape, b_shape = (g, m, k), (g, n, k)
            sa_shape, sb_shape = (g, m), (g, n)
            out_shape, out_stride = (g, m, n), (m * n, n, 1)
            end = 0
        a = torch.empty(a_shape, device=device, dtype=dtype)
        b = torch.empty(b_shape, device=device, dtype=dtype).transpose(-2, -1)
        sa = torch.empty(sa_shape, device=device, dtype=torch.float32)
        sb = torch.empty(sb_shape, device=device, dtype=torch.float32)
        offs = (
            None
            if layout == "batched"
            else torch.tensor(
                [end * (group + 1) // g for group in range(g)],
                device=device,
                dtype=torch.int32,
            )
        )
        expected = torch.empty_strided(
            out_shape, out_stride, device=device, dtype=torch.bfloat16
        )
        compiled = torch.compile(
            torch._scaled_grouped_mm, fullgraph=True, dynamic=False
        )
        with (
            config.patch(
                force_disable_caches=True,
                max_autotune_gemm=True,
                max_autotune_gemm_backends=backends,
            ),
            patch("torch._inductor.kernel.mm_grouped.early_config_prune") as prune,
            patch("torch._inductor.kernel.mm_grouped.create_offsets") as generate,
            patch(
                "torch._inductor.kernel.mm_grouped.autotune_select_algorithm"
            ) as select,
        ):
            actual, code = run_and_get_code(
                compiled, a, b, sa, sb, offs=offs, out_dtype=torch.bfloat16
            )
        prune.assert_not_called()
        generate.assert_not_called()
        select.assert_not_called()
        self.assertEqual(actual, expected)
        self.assertEqual(actual.stride(), expected.stride())
        self.assertNotRegex(
            "\n".join(code),
            r"(?:torch\.ops\.aten\._scaled_grouped_mm\.default|"
            r"extern_kernels\._scaled_grouped_mm)\(",
        )
        self.assertNotIn("triton_tem_fused", "\n".join(code))

    @onlyCUDA
    @parametrize("layout", ["ragged_m", "ragged_n"])
    @dtypes(torch.float8_e4m3fn)
    def test_scaled_zero_groups_nonempty_falls_back(self, device, dtype, layout):
        from torch._inductor import config
        from torch._inductor.exc import InductorError
        from torch._inductor.graph import GraphLowering

        m, n, k = 16, 32, 64
        if layout == "ragged_m":
            a_shape, b_shape = (m, k), (0, n, k)
            sa_shape, sb_shape = (m,), (0, n)
        else:
            a_shape, b_shape = (0, m, k), (n, k)
            sa_shape, sb_shape = (0, m), (n,)
        a = torch.empty(a_shape, device=device, dtype=dtype)
        b = torch.empty(b_shape, device=device, dtype=dtype).transpose(-2, -1)
        sa = torch.empty(sa_shape, device=device, dtype=torch.float32)
        sb = torch.empty(sb_shape, device=device, dtype=torch.float32)
        offs = torch.empty(0, device=device, dtype=torch.int32)
        codes = []

        def capture(code):
            codes.append(code)
            raise RuntimeError("GroupedMMCodeCaptured")

        compiled = torch.compile(
            torch._scaled_grouped_mm, fullgraph=True, dynamic=False
        )
        with (
            config.patch(force_disable_caches=True, max_autotune_gemm=True),
            patch.object(GraphLowering, "save_output_code", capture),
            self.assertRaisesRegex(InductorError, "GroupedMMCodeCaptured"),
        ):
            compiled(a, b, sa, sb, offs=offs, out_dtype=torch.bfloat16)
        self.assertRegex(
            "\n".join(codes),
            r"(?:torch\.ops\.aten\._scaled_grouped_mm\.default|"
            r"extern_kernels\._scaled_grouped_mm)\(",
        )
        self.assertNotIn("triton_tem_fused", "\n".join(codes))

    @onlyCUDA
    @parametrize("triton_only", [False, True])
    @dtypes(torch.float8_e4m3fn)
    def test_mxfp8_falls_back_before_template(self, device, dtype, triton_only):
        from torch._inductor import config
        from torch._inductor.exc import InductorError
        from torch._inductor.graph import GraphLowering

        a = torch.empty((384, 256), dtype=dtype, device=device)
        b = torch.empty((2, 128, 256), dtype=dtype, device=device).transpose(-2, -1)
        sa = torch.empty((512, 8), dtype=torch.float8_e8m0fnu, device=device)
        sb = torch.empty((2, 1024), dtype=torch.float8_e8m0fnu, device=device)
        offs = torch.tensor([160, 384], dtype=torch.int32, device=device)
        codes = []

        def capture(code):
            codes.append(code)
            raise RuntimeError("GroupedMMCodeCaptured")

        compiled = torch.compile(
            torch._scaled_grouped_mm, fullgraph=True, dynamic=False
        )
        with (
            config.patch(
                force_disable_caches=True,
                max_autotune_gemm=triton_only,
                max_autotune_gemm_backends="TRITON" if triton_only else "ATEN,TRITON",
            ),
            patch.object(GraphLowering, "save_output_code", capture),
            self.assertRaisesRegex(InductorError, "GroupedMMCodeCaptured"),
        ):
            compiled(a, b, sa, sb, offs=offs, out_dtype=torch.bfloat16)
        text = "\n".join(codes)
        self.assertIn("torch.ops.aten._scaled_grouped_mm.default(", text)
        self.assertNotIn("triton_tem_fused", text)

    @onlyCUDA
    @parametrize("triton_only", [False, True])
    @parametrize("layout", ["ragged_m", "ragged_n", "ragged_k", "batched"])
    @dtypes(torch.bfloat16)
    def test_zero_groups(self, device, dtype, triton_only, layout):
        from torch._inductor import config
        from torch._inductor.utils import run_and_get_code

        m, n, k = 16, 32, 64
        a_shape = (m, k) if layout in {"ragged_m", "ragged_k"} else (0, m, k)
        b_shape = (n, k) if layout in {"ragged_n", "ragged_k"} else (0, n, k)
        a = torch.empty(a_shape, device=device, dtype=dtype)
        b = torch.empty(b_shape, device=device, dtype=dtype).transpose(-2, -1)
        offs = (
            None
            if layout == "batched"
            else torch.empty(0, device=device, dtype=torch.int32)
        )
        expected = F.grouped_mm(a, b, offs=offs)
        compiled = torch.compile(F.grouped_mm, fullgraph=True, dynamic=False)
        with (
            config.patch(
                force_disable_caches=True,
                max_autotune_gemm=True,
                max_autotune_gemm_backends="TRITON" if triton_only else "ATEN,TRITON",
            ),
            patch("torch._inductor.kernel.mm_grouped.early_config_prune") as prune,
            patch("torch._inductor.kernel.mm_grouped.create_offsets") as create_offsets,
            patch(
                "torch._inductor.kernel.mm_grouped.autotune_select_algorithm"
            ) as autotune,
        ):
            actual, code = run_and_get_code(compiled, a, b, offs=offs)
        prune.assert_not_called()
        create_offsets.assert_not_called()
        autotune.assert_not_called()
        self.assertEqual(actual.shape, expected.shape)
        self.assertEqual(actual.stride(), expected.stride())
        self.assertEqual(actual.dtype, expected.dtype)
        self.assertEqual(actual.device, expected.device)
        if actual.numel() == 0:
            self.assertEqual(actual, expected)
        text = "\n".join(code)
        self.assertIn("_grouped_mm(", text)
        self.assertNotIn("triton_tem_fused", text)

    @onlyCUDA
    @parametrize("ctas_per_sm", [1, 2, 4])
    @parametrize("layout", ["ragged_m", "ragged_k"])
    @dtypes(torch.bfloat16)
    def test_persistent_multiple_rounds(self, device, dtype, ctas_per_sm, layout):
        from torch._inductor.utils import get_num_sms

        block_m, block_n = 64, 64
        max_grid = get_num_sms() * 4
        m, n, k = block_m * (max_grid + 1) + 1, 65, 128
        if layout == "ragged_m":
            lengths = [0, m, 0, m + block_m + 16]
            a = torch.randn(sum(lengths), k, device=device, dtype=dtype)
            b = torch.randn(len(lengths), n, k, device=device, dtype=dtype)
            b = b.transpose(-2, -1)
            tiles_per_group = [
                ((length + block_m - 1) // block_m) * ((n + block_n - 1) // block_n)
                for length in lengths
            ]
        else:
            lengths = [0, 48, 0, 80]
            a = torch.randn(m, k, device=device, dtype=dtype)
            b = torch.randn(n, k, device=device, dtype=dtype).t()
            tiles_per_group = [
                ((m + block_m - 1) // block_m) * ((n + block_n - 1) // block_n)
            ] * len(lengths)
        launch_grid = get_num_sms() * ctas_per_sm
        self.assertGreater(sum(tiles_per_group), 2 * launch_grid)
        self.assertGreater(tiles_per_group[1], 2 * launch_grid)
        self.assertGreater(tiles_per_group[-1], 2 * launch_grid)
        offs = torch.tensor(lengths, device=device, dtype=torch.int32).cumsum(
            0, dtype=torch.int32
        )
        a_ref, b_ref = a.cpu().double(), b.cpu().double()
        ref = []
        start = 0
        for group, length in enumerate(lengths):
            end = start + length
            ref.append(
                a_ref[start:end] @ b_ref[group]
                if layout == "ragged_m"
                else a_ref[:, start:end] @ b_ref[start:end]
            )
            start = end
        expected = (torch.cat(ref) if layout == "ragged_m" else torch.stack(ref)).to(
            device=device, dtype=dtype
        )
        self.check_compiled(a, b, offs, expected, ctas_per_sm, block_m, block_n)

    @onlyCUDA
    @parametrize("ctas_per_sm", [1, 2, 4])
    @parametrize("layout", ["ragged_n", "batched"])
    @parametrize("k", [64, 70])
    @dtypes(torch.bfloat16)
    def test_bf16_3d_layouts_and_tails(self, device, dtype, ctas_per_sm, layout, k):
        m = 17
        padded_k = (k + 7) // 8 * 8
        if layout == "ragged_n":
            lengths = [0, 16, 48, 0, 65]
            a = torch.randn(len(lengths), m, padded_k, device=device, dtype=dtype)
            a = a[..., :k]
            b = torch.randn(sum(lengths), padded_k, device=device, dtype=dtype)[:, :k].t()
            offs = torch.tensor(lengths, device=device, dtype=torch.int32).cumsum(
                0, dtype=torch.int32
            )
            a_ref, b_ref = a.cpu().double(), b.cpu().double()
            ref = []
            start = 0
            for group, length in enumerate(lengths):
                end = start + length
                ref.append(a_ref[group] @ b_ref[:, start:end])
                start = end
            expected = torch.cat(ref, dim=1)
        else:
            g, n = 3, 65
            a = torch.randn(g, m, padded_k, device=device, dtype=dtype)[..., :k]
            b = torch.randn(g, n, padded_k, device=device, dtype=dtype)[..., :k]
            b = b.transpose(-2, -1)
            offs = None
            expected = a.cpu().double() @ b.cpu().double()
        self.check_compiled(
            a, b, offs, expected.to(device=device, dtype=dtype), ctas_per_sm
        )

    @onlyCUDA
    @parametrize("ctas_per_sm", [1, 2, 4])
    @parametrize("k_stride", [1, 2])
    @parametrize("empty_groups", [False, True])
    @dtypes(torch.bfloat16)
    def test_ragged_k(self, device, dtype, ctas_per_sm, k_stride, empty_groups):
        m, n, k = 17, 65, 128
        a = torch.randn(k * k_stride, 24, device=device, dtype=dtype).t()[
            :m, ::k_stride
        ]
        b = torch.randn(k * k_stride, 72, device=device, dtype=dtype)[::k_stride, :n]
        ends = [0, 48, 48, 128] if empty_groups else [48, 128]
        offs = torch.tensor(ends, device=device, dtype=torch.int32)
        a_ref, b_ref = a.cpu().double(), b.cpu().double()
        ref = []
        start = 0
        for end in ends:
            ref.append(a_ref[:, start:end] @ b_ref[start:end, :])
            start = end
        expected = torch.stack(ref).to(device=device, dtype=dtype)
        self.check_compiled(a, b, offs, expected, ctas_per_sm)

    @onlyCUDA
    @parametrize("ctas_per_sm", [1, 2, 4])
    @parametrize("k", [64, 70])
    @dtypes(torch.bfloat16)
    def test_ragged_m_and_k_tail(self, device, dtype, ctas_per_sm, k):
        rows = [0, 16, 48, 0, 65]
        n = 65
        active = sum(rows)
        padded_k = (k + 7) // 8 * 8
        a = torch.randn(active, padded_k, device=device, dtype=dtype)[:, :k]
        b = torch.randn(len(rows), n, padded_k, device=device, dtype=dtype)
        b = b[:, :, :k].transpose(-2, -1)
        offs = torch.tensor(rows, device=device, dtype=torch.int32).cumsum(
            0, dtype=torch.int32
        )
        a_ref, b_ref = a.cpu().double(), b.cpu().double()
        ref = []
        start = 0
        for group, count in enumerate(rows):
            ref.append(a_ref[start : start + count] @ b_ref[group])
            start += count
        expected = torch.cat(ref).to(device=device, dtype=dtype)
        self.check_compiled(a, b, offs, expected, ctas_per_sm)

    @onlyCUDA
    @parametrize("model", ["deepseek", "qwen3", "qwen35"])
    @parametrize("role", ["forward", "activation_gradient", "weight_gradient"])
    @dtypes(torch.bfloat16)
    def test_torchtitan_trace(self, device, dtype, model, role):
        k, n, forward_lengths, backward_lengths = _TRACE_CASES[model]
        if role == "activation_gradient":
            k, n = n, k
        lengths = forward_lengths if role == "forward" else backward_lengths
        total, groups = sum(lengths), len(lengths)
        if role == "weight_gradient":
            a_shape, b_shape = (k, total), (total, n)
            a_stride, b_stride = (1, k), (n, 1)
        else:
            a_shape, b_shape = (total, k), (groups, k, n)
            a_stride = (k, 1)
            b_stride = (k * n, 1, k) if role == "forward" else (k * n, n, 1)
        a = torch.empty_strided(a_shape, a_stride, device=device, dtype=dtype)
        b = torch.empty_strided(b_shape, b_stride, device=device, dtype=dtype)
        a.normal_(0, 0.05)
        b.normal_(0, 0.05)
        if role == "activation_gradient":
            self.assertEqual(a.shape, (total, _TRACE_CASES[model][1]))
            self.assertEqual(
                b.shape, (groups, _TRACE_CASES[model][1], _TRACE_CASES[model][0])
            )
        offs = torch.tensor(lengths, device=device, dtype=torch.int32).cumsum(
            0, dtype=torch.int32
        )
        expected = F.grouped_mm(a, b, offs=offs)
        actual = self.check_compiled(a, b, offs, expected, 2, block_m=128, block_n=128)
        self.assertEqual(actual, expected, atol=0.02, rtol=0.02)
        start = 0
        for group, length in enumerate(lengths):
            end = start + length
            if length and group in {0, groups // 2, groups - 1}:
                if role == "weight_gradient":
                    left, right, selected = a[:, start:end], b[start:end], actual[group]
                else:
                    left, right, selected = a[start:end], b[group], actual[start:end]
                rows = sorted({0, left.shape[0] // 2, left.shape[0] - 1})
                cols = sorted({0, right.shape[1] // 2, right.shape[1] - 1})
                reference = left[rows].cpu().double() @ right[:, cols].cpu().double()
                self.assertEqual(
                    selected[rows][:, cols].cpu().double(),
                    reference,
                    atol=0.02,
                    rtol=0.02,
                )
            start = end

    @onlyCUDA
    @dtypes(torch.bfloat16)
    def test_torchtitan_compiled_backward(self, device, dtype):
        from torch._inductor import config
        from torch._inductor.kernel.mm_grouped import Config, is_ppu_sm89
        from torch._inductor.utils import run_and_get_code

        if not is_ppu_sm89(torch.device(device)):
            self.skipTest("Requires PPU SM89")

        k, n, lengths, _ = _TRACE_CASES["deepseek"]
        total, groups = sum(lengths), len(lengths)
        a = torch.randn(total, k, device=device, dtype=dtype) * 0.05
        b = torch.randn(groups, n, k, device=device, dtype=dtype).transpose(-2, -1)
        b = b * 0.05
        a.requires_grad_()
        b.requires_grad_()
        a_ref = a.detach().clone().requires_grad_()
        b_ref = b.detach().clone().requires_grad_()
        offs = torch.tensor(lengths, device=device, dtype=torch.int32).cumsum(
            0, dtype=torch.int32
        )
        grad = torch.randn(total, n, device=device, dtype=dtype) * 0.05
        expected = F.grouped_mm(a_ref, b_ref, offs=offs)
        expected.backward(grad)
        cfg = Config(
            {
                "BLOCK_M": 128,
                "BLOCK_N": 128,
                "BLOCK_K": 32,
                "NUM_CONSUMER_GROUPS": 1,
                "CTAS_PER_SM": 2,
            },
            num_stages=3,
            num_warps=4,
        )
        compiled = torch.compile(
            F.grouped_mm,
            fullgraph=True,
            dynamic=False,
            options={
                "max_autotune_gemm": True,
                "max_autotune_gemm_backends": "TRITON",
                "triton.cudagraphs": False,
            },
        )

        def train():
            out = compiled(a, b, offs=offs)
            out.backward(grad)
            return out

        with (
            config.patch(fx_graph_cache=False, fx_graph_remote_cache=False),
            patch(
                "torch._inductor.kernel.mm_grouped.grouped_mm_ppu_configs",
                return_value=[cfg],
            ),
        ):
            actual, code = run_and_get_code(train)
        backward = "\n".join(text for text in code if "_backward" in text)
        self.assertGreaterEqual(backward.count("tidx += NUM_SMS * CTAS_PER_SM"), 2)
        self.assertNotIn("EVEN_K", backward)
        self.assertEqual(actual, expected, atol=0.02, rtol=0.02)
        self.assertEqual(a.grad, a_ref.grad, atol=0.02, rtol=0.02)
        self.assertEqual(b.grad, b_ref.grad, atol=0.02, rtol=0.02)


@unittest.skipIf(
    not (getattr(torch.version, "ppu", None) and TEST_CUDA and has_triton()),
    "Requires PPU and Triton",
)
class TestGroupedMMCPU(InductorTestCase):
    @dtypes(torch.bfloat16)
    def test_cpu_triton_backend(self, device, dtype):
        from torch._inductor import config
        from torch._inductor.utils import run_and_get_code

        a = torch.randn(16, 64, device=device, dtype=dtype)
        b = torch.randn(2, 32, 64, device=device, dtype=dtype).transpose(-2, -1)
        offs = torch.tensor([8, 16], device=device, dtype=torch.int32)
        expected = torch.cat(
            [a[:8].double() @ b[0].double(), a[8:].double() @ b[1].double()]
        )
        get_capability = torch.cuda.get_device_capability

        def checked_capability(device=None):
            if isinstance(device, torch.device):
                self.assertNotEqual(device.type, "cpu")
            return get_capability(device)

        compiled = torch.compile(F.grouped_mm, fullgraph=True, dynamic=False)
        with (
            config.patch(
                force_disable_caches=True,
                cpu_backend="triton",
                max_autotune_gemm=True,
                max_autotune_gemm_backends="ATEN,TRITON",
            ),
            patch.object(torch.cuda, "get_device_capability", checked_capability),
        ):
            actual, code = run_and_get_code(compiled, a, b, offs=offs)
        self.assertEqual(actual, expected.to(dtype=dtype), atol=0.125, rtol=0.01)
        self.assertIn("_grouped_mm(", "\n".join(code))
        self.assertNotIn("triton_tem_fused", "\n".join(code))


class TestGroupedMMAdmission(TestCase):
    def setUp(self):
        super().setUp()
        from torch._native.ops.grouped_mm import impl

        self.impl = impl

    def inputs(self, scaled=False, m=128, g=2, k=64, n=128):
        shapes = [(m, k), (g, k, n), (g,)]
        types = [torch.bfloat16, torch.bfloat16, torch.int32]
        if scaled:
            shapes += [(m,), (g, n)]
            types = [torch.float8_e4m3fn, torch.float8_e4m3fn, torch.int32,
                     torch.float32, torch.float32]
        tensors = []
        for shape, dtype in zip(shapes, types):
            tensor = Mock(spec=torch.Tensor)
            tensor.is_cuda = True
            tensor.device = torch.device("cuda:0")
            tensor.dtype = dtype
            tensor.dim.return_value = len(shape)
            tensor.size.side_effect = lambda dim, shape=shape: shape[dim]
            tensor.stride.return_value = 1
            tensor.is_contiguous.return_value = True
            tensors.append(tensor)
        return tensors

    def condition(self, tensors, scaled):
        a, b, offs, *scales = tensors
        if scaled:
            return self.impl._scaled_grouped_mm_cond(a, b, *scales, offs=offs)
        return self.impl._grouped_mm_cond(a, b, offs=offs)

    @parametrize("scaled", [False, True])
    @parametrize("bad_device", ["cpu", "cuda:1"])
    def test_device_rejection(self, scaled, bad_device):
        for index in range(5 if scaled else 3):
            with self.subTest(index=index):
                tensors = self.inputs(scaled)
                tensors[index].device = torch.device(bad_device)
                tensors[index].is_cuda = bad_device != "cpu"
                with patch.object(self.impl, "_is_ppu_sm89") as query:
                    self.assertFalse(self.condition(tensors, scaled))
                    query.assert_not_called()

    @parametrize("scaled", [False, True])
    @parametrize("empty", ["rows", "groups", "k", "n"])
    def test_empty_rejection(self, scaled, empty):
        kwargs = {"rows": {"m": 0}, "groups": {"g": 0},
                  "k": {"k": 0}, "n": {"n": 0}}[empty]
        with patch.object(self.impl, "_is_ppu_sm89") as query:
            self.assertFalse(self.condition(self.inputs(scaled, **kwargs), scaled))
            query.assert_not_called()

    @parametrize("scaled", [False, True])
    def test_large_shape_admitted(self, scaled):
        tensors = self.inputs(scaled, m=4096, g=8, k=4096, n=4096)
        with patch.object(self.impl, "_is_ppu_sm89", return_value=True):
            self.assertTrue(self.condition(tensors, scaled))
        config = self.impl._pick_config("fp8" if scaled else "bf16", 8, 4096, 4096, 4096)
        self.assertEqual(config["CTAS_PER_SM"], 2)

    @parametrize("dtype", [torch.bfloat16, torch.float16, torch.float8_e4m3fn])
    def test_skew_shape_routing(self, dtype):
        scaled = dtype == torch.float8_e4m3fn
        tensors = self.inputs(scaled, m=4096, g=8, k=1536, n=4096)
        tensors[0].dtype = tensors[1].dtype = dtype
        with patch.object(self.impl, "_is_ppu_sm89", return_value=True) as query:
            self.assertEqual(self.condition(tensors, scaled), dtype != torch.bfloat16)
            if dtype == torch.bfloat16:
                query.assert_not_called()
            else:
                query.assert_called_once()
        self.assertNotIn(("bf16", 8, 4096, 4096, 1536), self.impl._CFG)


@unittest.skipIf(
    not (getattr(torch.version, "ppu", None) and TEST_CUDA and has_triton()),
    "Requires PPU and Triton",
)
class TestGroupedMMNative(TestCase):
    def setUp(self):
        super().setUp()
        from torch._native.ops.grouped_mm import impl

        self.impl = impl

    def check_device(self, device):
        if not self.impl._is_ppu_sm89(torch.device(device)):
            self.skipTest("Requires PPU SM89")

    def inputs(self, device, dtype, k=128, n=256, groups=4, rows_per_group=17):
        lengths = [0, 47, 0, 81] if groups == 4 else [rows_per_group] * groups
        a = torch.randn(sum(lengths), k, device=device, dtype=torch.float32).to(dtype)
        b = torch.randn(groups, n, k, device=device, dtype=torch.float32).to(dtype)
        offs = torch.tensor(lengths, device=device, dtype=torch.int32).cumsum(
            0, dtype=torch.int32
        )
        return a, b.transpose(-2, -1), offs, lengths

    def reference(self, a, b, lengths):
        a, b = a.cpu().double(), b.cpu().double()
        chunks = []
        start = 0
        for group, length in enumerate(lengths):
            chunks.append(a[start:start + length] @ b[group])
            start += length
        return torch.cat(chunks)

    @onlyCUDA
    @dtypes(torch.bfloat16, torch.float16, torch.float8_e4m3fn)
    @parametrize("shape", [(128, 128), (128, 144), (128, 192), (128, 256),
                           (128, 384), (128, 640), (128, 1152), (128, 1408),
                           (128, 3200), (48, 256), (80, 256), (96, 256),
                           (160, 256), (48, 144)])
    def test_triton_tails_and_canary(self, device, dtype, shape):
        from torch._native.ops.grouped_mm.triton_kernels import grouped_mm_triton

        self.check_device(device)
        k, n = shape
        a, b, offs, lengths = self.inputs(device, dtype, k, n)
        active = a.size(0)
        a = torch.cat([a, a.new_zeros(7, k)])
        output_dtype = torch.float16 if dtype == torch.float16 else torch.bfloat16
        storage = torch.full((active + 9, n + 256), 13, device=device, dtype=output_dtype)
        out = storage[1:-1, :n]
        reference = self.reference(a, b, lengths)
        scales = {}
        if dtype == torch.float8_e4m3fn:
            sa = torch.rand(a.size(0), device=device) + 0.5
            sb = torch.rand(b.size(0), n + 16, device=device)[:, :n] + 0.5
            padded_sb = torch.empty(b.size(0), n + 16, device=device)
            padded_sb[:, :n] = sb
            sb = padded_sb[:, :n]
            scales = {"scale_a": sa, "scale_b": sb, "fp8_native_dot": True}
            per_row = torch.repeat_interleave(sb.cpu().double(), torch.tensor(lengths), dim=0)
            reference *= sa[:active].cpu().double()[:, None] * per_row
        self.assertIs(
            grouped_mm_triton(a, b, offs, out=out, BLOCK_N=256, **scales), out
        )
        self.assertEqual(out[:active].cpu(), reference.to(output_dtype), atol=0.125, rtol=0.02)
        self.assertEqual(storage[0], torch.full_like(storage[0], 13))
        self.assertEqual(storage[-1], torch.full_like(storage[-1], 13))
        self.assertEqual(storage[:, n:], torch.full_like(storage[:, n:], 13))
        self.assertEqual(out[active:], torch.full_like(out[active:], 13))

    @onlyCUDA
    @dtypes(torch.bfloat16, torch.float16, torch.float8_e4m3fn)
    @parametrize("operand", ["a", "b", "out"])
    @largeTensorTest("5GB")
    def test_triton_large_pointer_offsets(self, device, dtype, operand):
        from torch._native.ops.grouped_mm.triton_kernels import grouped_mm_triton

        self.check_device(device)
        k, n = 48, 144
        a, b, offs, lengths = self.inputs(device, dtype, k, n, groups=3, rows_per_group=1)
        expected = self.reference(a, b, lengths)
        output_dtype = torch.float16 if dtype == torch.float16 else torch.bfloat16
        out = torch.empty(3, n, device=device, dtype=output_dtype)
        scales = {}
        if dtype == torch.float8_e4m3fn:
            sa = torch.rand(3, device=device) + 0.5
            sb = torch.rand(3, n, device=device) + 0.5
            expected *= sa.cpu().double()[:, None] * sb.cpu().double()
            scales = {"scale_a": sa, "scale_b": sb, "fp8_native_dot": True}
        stride = (1 << 30) + 128
        self.assertLess(stride, 1 << 31)
        self.assertGreater(2 * stride, (1 << 31) - 1)
        if operand == "a":
            padded = torch.empty_strided((3, k), (stride, 1), device=device, dtype=dtype)
            padded.copy_(a)
            a = padded
        elif operand == "b":
            padded = torch.empty_strided((3, k, n), (stride, 1, k), device=device, dtype=dtype)
            padded.copy_(b)
            b = padded
        else:
            out = torch.empty_strided((3, n), (stride, 1), device=device, dtype=output_dtype)
        self.assertIs(grouped_mm_triton(a, b, offs, out=out, **scales), out)
        self.assertEqual(out.cpu(), expected.to(output_dtype), atol=0.125, rtol=0.02)

    @onlyCUDA
    @dtypes(torch.float8_e4m3fn)
    @parametrize("n", [128, 144])
    @largeTensorTest("9GB")
    def test_triton_large_scale_b_offset(self, device, dtype, n):
        from torch._native.ops.grouped_mm.triton_kernels import grouped_mm_triton

        self.check_device(device)
        a, b, offs, lengths = self.inputs(device, dtype, k=48, n=n, groups=3, rows_per_group=1)
        sa = torch.rand(3, device=device) + 0.5
        sb = torch.rand(3, n, device=device) + 0.5
        expected = self.reference(a, b, lengths) * sa.cpu().double()[:, None] * sb.cpu().double()
        stride = (1 << 30) + 128
        self.assertGreater(2 * stride, (1 << 31) - 1)
        padded_sb = torch.empty_strided((3, n), (stride, 1), device=device, dtype=torch.float32)
        padded_sb.copy_(sb)
        actual = grouped_mm_triton(a, b, offs, scale_a=sa, scale_b=padded_sb, fp8_native_dot=True)
        self.assertEqual(actual.cpu(), expected.to(torch.bfloat16), atol=0.125, rtol=0.02)

    @onlyCUDA
    @dtypes(torch.bfloat16)
    @largeTensorTest("5GB")
    def test_eager_66_experts_large_weight_offset(self, device, dtype):
        from torch._native.ops.grouped_mm.triton_kernels import grouped_mm_triton

        self.check_device(device)
        groups, k, n = 66, 4096, 8192
        a = torch.full((1, k), 0.125, device=device, dtype=dtype)
        b = torch.empty(groups, n, k, device=device, dtype=dtype).transpose(-2, -1)
        b[-1].fill_(0.25)
        offs = torch.zeros(groups, device=device, dtype=torch.int32)
        offs[-1] = 1
        self.assertEqual((groups - 1) * b.stride(0), 2181038080)
        self.assertTrue(self.impl._grouped_mm_cond(a, b, offs))
        with patch("torch._native.ops.grouped_mm.triton_kernels.grouped_mm_triton",
                   wraps=grouped_mm_triton) as launch:
            actual = F.grouped_mm(a, b, offs=offs)
            launch.assert_called_once()
        expected = torch.full((1, n), k * 0.125 * 0.25, dtype=dtype)
        self.assertEqual(actual.cpu(), expected, atol=0, rtol=0)

    @onlyCUDA
    @dtypes(torch.bfloat16, torch.float8_e4m3fn)
    def test_actual_device_rejection(self, device, dtype):
        self.check_device(device)
        a, b, offs, _ = self.inputs(device, dtype)
        scaled = dtype == torch.float8_e4m3fn
        tensors = [a, b, offs]
        if scaled:
            tensors += [torch.ones(a.size(0), device=device),
                        torch.ones(b.size(0), b.size(2), device=device)]

        def condition(values):
            a, b, offs, *scales = values
            if scaled:
                return self.impl._scaled_grouped_mm_cond(a, b, *scales, offs=offs)
            return self.impl._grouped_mm_cond(a, b, offs=offs)

        self.assertTrue(condition(tensors))
        devices = ["cpu"]
        if torch.cuda.device_count() >= 2:
            devices.append(f"cuda:{(a.get_device() + 1) % torch.cuda.device_count()}")
        for target in devices:
            for index, tensor in enumerate(tensors):
                values = tensors.copy()
                values[index] = tensor.to(target)
                with patch.object(self.impl, "_is_ppu_sm89") as query:
                    self.assertFalse(condition(values))
                    query.assert_not_called()

    @onlyCUDA
    @dtypes(torch.bfloat16)
    def test_eager_backward(self, device, dtype):
        self.check_device(device)
        a, b, offs, lengths = self.inputs(device, dtype)
        a.requires_grad_()
        b.requires_grad_()
        grad = torch.randn(a.size(0), b.size(2), device=device, dtype=dtype)
        from torch._native.ops.grouped_mm.triton_kernels import grouped_mm_triton

        with patch("torch._native.ops.grouped_mm.triton_kernels.grouped_mm_triton",
                   wraps=grouped_mm_triton) as launch:
            actual = F.grouped_mm(a, b, offs=offs)
            actual.backward(grad)
            self.assertGreaterEqual(launch.call_count, 2)
        a_ref = a.detach().cpu().double().requires_grad_()
        b_ref = b.detach().cpu().double().requires_grad_()
        expected = torch.cat([a_ref[:47] @ b_ref[1], a_ref[47:] @ b_ref[3]])
        expected.backward(grad.cpu().double())
        self.assertEqual(actual.cpu(), expected.detach().to(dtype), atol=0.125, rtol=0.02)
        self.assertEqual(a.grad.cpu(), a_ref.grad.to(dtype), atol=0.125, rtol=0.02)
        self.assertEqual(b.grad.cpu(), b_ref.grad.to(dtype), atol=0.125, rtol=0.02)

    @onlyCUDA
    @dtypes(torch.bfloat16)
    def test_eager_skew_route(self, device, dtype):
        from torch._native.ops.grouped_mm.triton_kernels import grouped_mm_triton
        from torch._inductor.utils import is_big_gpu

        self.check_device(device)
        lengths = [16, 32, 48, 128, 256, 512, 1024, 2048]
        a = torch.randn(4096, 1536, device=device, dtype=dtype) * 0.05
        b = torch.randn(8, 4096, 1536, device=device, dtype=dtype).transpose(-2, -1)
        b.mul_(0.05)
        offs = torch.tensor(lengths, device=device, dtype=torch.int32).cumsum(
            0, dtype=torch.int32
        )
        self.assertFalse(self.impl._grouped_mm_cond(a, b, offs))
        is_big_gpu.cache_clear()
        self.addCleanup(is_big_gpu.cache_clear)
        self.assertTrue(is_big_gpu(torch.device(device)))
        with (
            patch("torch._native.ops.grouped_mm.triton_kernels.grouped_mm_triton",
                  wraps=grouped_mm_triton) as launch,
            torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CUDA]
            ) as prof,
        ):
            actual = F.grouped_mm(a, b, offs=offs)
            torch.cuda.synchronize(device)
            launch.assert_not_called()
        kernels = [event.name for event in prof.events()
                   if event.device_type == torch.autograd.DeviceType.CUDA]
        self.assertTrue(kernels)
        self.assertFalse(any("ppu_gg_prepare_kernel" in name for name in kernels))
        self.assertFalse(any("_gg_kernel" in name for name in kernels))
        reference = self.reference(a, b, lengths).to(dtype)
        self.assertEqual(actual[:sum(lengths)].cpu(), reference, atol=0.02, rtol=0.02)

    def actlize(self, a, b, offs):
        with patch.object(self.impl, "_is_ppu_sm89", return_value=False):
            return F.grouped_mm(a, b, offs=offs)

    @onlyCUDA
    @dtypes(torch.bfloat16)
    def test_actlize_streams(self, device, dtype):
        self.check_device(device)
        streams = [torch.cuda.Stream(device=device) for _ in range(2)]
        inputs = [
            self.inputs(device, dtype, k=1024, n=512, groups=g, rows_per_group=193)
            for g in (3, 8)
        ]
        expected = [self.reference(a, b, lengths).to(device=device, dtype=dtype)
                    for a, b, _, lengths in inputs]
        for stream in streams:
            stream.wait_stream(torch.cuda.current_stream(device))
        results = []
        for _ in range(20):
            for stream, (a, b, offs, _) in zip(streams, inputs):
                with torch.cuda.stream(stream):
                    results.append(self.actlize(a, b, offs))
        for stream in streams:
            stream.synchronize()
        for index, result in enumerate(results):
            self.assertEqual(result, expected[index % 2], atol=0.125, rtol=0.02)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            self.actlize(*inputs[0][:3])
        self.assertTrue(any("ppu_gg_prepare_kernel" in event.name for event in prof.events()))

    @onlyCUDA
    @dtypes(torch.bfloat16)
    def test_actlize_graph(self, device, dtype):
        self.check_device(device)
        for groups in (2, 16, 3):
            a, b, offs, lengths = self.inputs(device, dtype, groups=groups)
            torch.cuda.synchronize(device)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                actual = self.actlize(a, b, offs)
            for _ in range(3):
                a.mul_(0.9)
                graph.replay()
                expected = self.reference(a, b, lengths).to(device=device, dtype=dtype)
                self.assertEqual(actual, expected, atol=0.125, rtol=0.02)

    @onlyCUDA
    @dtypes(torch.bfloat16)
    def test_actlize_multidevice(self, device, dtype):
        self.check_device(device)
        if torch.cuda.device_count() < 2:
            self.skipTest("Requires two CUDA devices")
        primary = torch.cuda.current_device()
        other = (primary + 1) % torch.cuda.device_count()
        inputs = [self.inputs(f"cuda:{index}", dtype, groups=3) for index in (primary, other)]
        for _ in range(3):
            for a, b, offs, lengths in inputs:
                expected = self.reference(a, b, lengths).to(dtype)
                for fn in (self.actlize, F.grouped_mm):
                    actual = fn(a, b, offs=offs)
                    self.assertEqual(torch.cuda.current_device(), primary)
                    self.assertEqual(actual.cpu(), expected, atol=0.125, rtol=0.02)
        a, b, offs, _ = inputs[0]
        _, other_b, other_offs, _ = inputs[1]
        self.assertFalse(self.impl._grouped_mm_cond(a, other_b, offs))
        self.assertFalse(self.impl._grouped_mm_cond(a, b, other_offs))
        self.assertFalse(self.impl._grouped_mm_cond(a.cpu(), b, offs))


instantiate_parametrized_tests(TestGroupedMMIsolation)
instantiate_parametrized_tests(TestGroupedMMAdmission)
instantiate_device_type_tests(TestGroupedMMNative, globals(), only_for="cuda")
instantiate_device_type_tests(TestGroupedMMPPU, globals(), only_for="cuda")
instantiate_device_type_tests(TestGroupedMMCPU, globals(), only_for="cpu")

if __name__ == "__main__":
    run_tests()
