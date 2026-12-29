"""Shared-read cat hooks; callers gate on the actual PPU SM80/SM89 device before importing."""

from __future__ import annotations

import dataclasses
import os
from collections.abc import Sequence
from typing import TYPE_CHECKING

import sympy

import torch
from torch.utils._ordered_set import OrderedSet

from . import config, ir
from .dependencies import Dep, MemoryDep
from .ir import is_triton, TensorBox
from .utils import sympy_product
from .virtualized import V


if TYPE_CHECKING:
    from .graph import GraphLowering
    from .scheduler import BaseSchedulerNode


# Set PYTORCH_DISABLE_PPU_SHARED_READ_CAT_OPT=1 before importing torch to restore
# the pre-optimization cat behavior on PPU SM80/SM89.
_PPU_SHARED_READ_CAT_OPT_DISABLED = (
    os.environ.get("PYTORCH_DISABLE_PPU_SHARED_READ_CAT_OPT") == "1"
)


def clear_pending_cat(graph: GraphLowering, node: torch.fx.Node) -> None:
    if _PPU_SHARED_READ_CAT_OPT_DISABLED:
        return
    # The cast may fall back; never keep a deferred cat record after consumption.
    if getattr(graph, "pending_shared_read_cats", None):
        graph.pending_shared_read_cats.pop(node, None)


def is_pending_shared_read_cat(
    graph: GraphLowering, node: torch.fx.Node, result: object
) -> bool:
    if _PPU_SHARED_READ_CAT_OPT_DISABLED:
        return False
    if len(node.users) != 1:
        return False
    records = getattr(graph, "pending_shared_read_cats", None)
    if not records:
        return False
    pending = records.get(next(iter(node.users)))
    return pending is not None and pending.result is result


def can_fuse_with_reduction(
    node1: BaseSchedulerNode, node2: BaseSchedulerNode
) -> bool:
    if _PPU_SHARED_READ_CAT_OPT_DISABLED:
        return True
    blocked = getattr(V.graph, "no_fuse_with_reduction", None)
    if (
        blocked
        and (node1.is_reduction() or node2.is_reduction())
        and ((node1.get_buffer_names() | node2.get_buffer_names()) & blocked)
    ):
        from .scheduler import WhyNoFuse

        WhyNoFuse(node1, node2)("shared-read cat preserves independent reduction")
        return False
    return True


@dataclasses.dataclass(frozen=True)
class PendingSharedReadCat:
    result: TensorBox
    inputs: tuple[TensorBox, ...]
    dim: int
    node: torch.fx.Node


def _cat_terminal_cast(node: torch.fx.Node) -> torch.fx.Node | None:
    if len(node.users) != 1:
        return None
    user = next(iter(node.users))
    if (
        user.op != "call_function"
        or user.target != torch.ops.prims.convert_element_type.default
        or len(user.args) != 2
        or user.args[0] is not node
        or user.kwargs
        or not user.users
        or not all(n.op == "output" for n in user.users)
        or node.meta.get("inductor_realize_to_strides", False)
    ):
        return None
    floating_dtypes = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
    val = node.meta.get("val")
    if (
        not isinstance(val, torch.Tensor)
        or val.dtype not in floating_dtypes
        or user.args[1] not in floating_dtypes
    ):
        return None
    return user


# Extern-kernel consumers must read a materialized contiguous buffer, so a cat
# feeding only them gains shared-read horizontal fusion without extra
# materialization. Pointwise/reduction consumers are excluded: the baseline
# scheduler may vertically fuse the branches into them, and forcing a
# slice-writer concat could regress.
_EXTERN_CAT_CONSUMER_TARGETS = (
    torch.ops.aten.mm.default,
    torch.ops.aten.addmm.default,
    torch.ops.aten.bmm.default,
    torch.ops.aten.convolution.default,
    torch.ops.aten._scaled_mm.default,
)


def _cat_extern_or_output_users(node: torch.fx.Node) -> bool:
    if not node.users:
        return False
    return all(
        user.op == "output"
        or (
            user.op == "call_function"
            and user.target in _EXTERN_CAT_CONSUMER_TARGETS
        )
        for user in node.users
    )


def _create_shared_read_cat(inputs: Sequence[TensorBox], dim: int) -> TensorBox:
    result = TensorBox(ir.ConcatKernel.create(inputs, dim))
    # Block fusion with reductions only; do not break read reuse between the two pointwise branches.
    if getattr(V.graph, "no_fuse_with_reduction", None) is None:
        V.graph.no_fuse_with_reduction = OrderedSet()
    V.graph.no_fuse_with_reduction.update(
        inp.get_name() for inp in result.data.data.inputs
    )
    return result


def _cat_read_patterns_compatible(
    reads: Sequence[OrderedSet[Dep]], numel: sympy.Expr
) -> bool:
    patterns = []
    for producer_reads in reads:
        producer_patterns = set()
        for dep in producer_reads:
            if not isinstance(dep, MemoryDep) or dep.is_indirect():
                return False
            if dep.is_scalar():
                continue
            index = V.graph.sizevars.simplify(dep.index - dep.get_offset())
            relative_dep = MemoryDep("", index, dep.var_names, dep.size)
            normalized = relative_dep.normalize()
            if normalized.is_contiguous() and V.graph.sizevars.statically_known_equals(
                dep.get_numel(), numel
            ):
                continue
            producer_patterns.add(relative_dep)
        if len(producer_patterns) > 1:
            return False
        patterns.append(producer_patterns)
    if not config.loop_ordering_after_fusion and (patterns[0] or patterns[1]):
        # Without post-fusion loop reordering, branches whose reads differ in
        # multiplicity can pick divergent loop orders and fail to fuse into a
        # single slice-writer kernel (a regression vs the plain pointwise cat).
        # Conservatively reject non-contiguous read patterns in that mode.
        return False
    return patterns[0] == patterns[1]


def _cat_inputs_share_read(inputs: Sequence[TensorBox]) -> bool:
    """Check whether two same-shape pointwise outputs can reuse elementwise reads via horizontal fusion."""
    if len(inputs) != 2 or config.max_fusion_size < 2 or not is_triton(inputs[0]):
        return False

    # Symbolic shapes must be provably equal; downstream a single-user terminal
    # real-float cast, direct outputs, or extern-kernel (GEMM/conv) consumers are
    # accepted. The latter covers autograd dchunk=cat feeding weight/activation
    # gradient GEMMs, whose output must be materialized contiguously anyway.
    if not (
        all(user.op == "output" for user in V.current_node.users)
        or _cat_terminal_cast(V.current_node) is not None
        or _cat_extern_or_output_users(V.current_node)
    ):
        return False
    fx_inputs = V.current_node.args[0]
    # Padding can call cat while the current FX node still has a single tensor input.
    if not isinstance(fx_inputs, (list, tuple)):
        return False
    if not all(
        len(node.users) == 1
        and V.current_node in node.users
        and isinstance(node.meta.get("val"), torch.Tensor)
        and node.meta["val"].is_contiguous()
        for node in fx_inputs
    ):
        return False
    # ConcatKernel prefers channels-last even for ambiguous contiguous inputs.
    if any(
        node.meta["val"].is_contiguous(memory_format=torch.channels_last)
        or node.meta["val"].is_contiguous(memory_format=torch.channels_last_3d)
        for node in fx_inputs
    ):
        return False

    producers = []
    for inp in inputs:
        # Only accept unmaterialized standalone producers; avoid copying views or layout-fixed buffers.
        if not (
            isinstance(inp, TensorBox)
            and isinstance(inp.data, ir.StorageBox)
            and isinstance(inp.data.data, ir.Pointwise)
        ):
            return False
        producers.append(inp.data.data)
    if producers[0] is producers[1]:
        return False
    size = producers[0].get_size()
    if not V.graph.sizevars.statically_known_list_equals(
        size, producers[1].get_size()
    ) or not all(V.graph.sizevars.statically_known_gt(s, 0) for s in size):
        return False

    # Compare full dependencies (buffers, indices and iteration domains), not just buffer names.
    # Shared scalar or broadcast reads alone do not justify horizontal fusion.
    reads = [producer.get_reads() for producer in producers]
    if config.max_fusion_unique_io_buffers is not None:
        read_names = {dep.name for producer_reads in reads for dep in producer_reads}
        if len(read_names) + len(producers) > config.max_fusion_unique_io_buffers:
            return False
    common_reads = reads[0] & reads[1]
    # A producer that the baseline materializes via realize-on-reuse carries a
    # dtype-rounding boundary (e.g. an FP32-computed value stored as BF16).
    # Fusing it into the shared-read cat kernel would recompute it in FP32 and
    # drop that rounding, changing results bit-for-bit. Reject already-realized
    # computed producers across both branches' reads, including branch-local
    # ones, to preserve the materialization.
    for dep in reads[0] | reads[1]:
        buf = V.graph.name_to_buffer.get(getattr(dep, "name", None))
        if isinstance(buf, ir.ComputedBuffer):
            return False
    if not any(
        isinstance(dep, MemoryDep)
        and not dep.is_indirect()
        and not dep.is_scalar()
        and dep.stride1_for_last_dim(result_for_complex_expression=False)
        and V.graph.sizevars.statically_known_equals(dep.get_numel(), sympy_product(size))
        for dep in common_reads
    ):
        return False
    if not _cat_read_patterns_compatible(reads, sympy_product(size)):
        return False
    # Use the scheduler's byte score and threshold before committing to two producers.
    shared_data_score = sum(V.graph.get_dep_size_hint(dep) for dep in common_reads)
    return (
        shared_data_score > 0
        and shared_data_score >= config.score_fusion_memory_threshold
    )


def try_shared_read_cat(
    inputs: Sequence[TensorBox],
    dim: int,
    *,
    has_multi_consumers: bool,
    horizontal_fuse_cat: bool,
    fusable_reduction: bool,
) -> TensorBox | None:
    if _PPU_SHARED_READ_CAT_OPT_DISABLED:
        return None
    if has_multi_consumers or not horizontal_fuse_cat or fusable_reduction:
        return None
    if not _cat_inputs_share_read(inputs):
        return None
    if (cast_node := _cat_terminal_cast(V.current_node)) is not None:
        from .lowering import pointwise_cat

        # Keep the cat IR legal until the cast consumes it and decides the final output storage.
        result = pointwise_cat(inputs, dim)
        if getattr(V.graph, "pending_shared_read_cats", None) is None:
            V.graph.pending_shared_read_cats = {}
        V.graph.pending_shared_read_cats[cast_node] = PendingSharedReadCat(
            result, tuple(inputs), dim, V.current_node
        )
        return result
    # Compute over the common input domain and write output slices directly so reads and intermediates are reused.
    return _create_shared_read_cat(inputs, dim)


def try_pushdown_terminal_cast(x: TensorBox, dtype: torch.dtype) -> TensorBox | None:
    if _PPU_SHARED_READ_CAT_OPT_DISABLED:
        return None
    if not getattr(V.graph, "pending_shared_read_cats", None):
        return None
    pending = V.graph.pending_shared_read_cats.pop(V.current_node, None)
    if (
        pending is not None
        and pending.result is x
        and isinstance(x.data, ir.StorageBox)
        and isinstance(x.data.data, ir.Pointwise)
        and not config.force_pointwise_cat
    ):
        from .lowering import to_dtype

        src_dtype = x.get_dtype()
        low_pr_fp = (torch.bfloat16, torch.float16)
        use_compute_types = not (
            config.emulate_precision_casts
            and (src_dtype in low_pr_fp or dtype in low_pr_fp)
        )
        # Only move the terminal cast; producer type promotion and rounding stay put.
        converted = [
            to_dtype(inp, dtype, copy=True, use_compute_types=use_compute_types)
            for inp in pending.inputs
        ]
        with V.graph.set_current_node(pending.node):
            return _create_shared_read_cat(converted, pending.dim)
    return None
