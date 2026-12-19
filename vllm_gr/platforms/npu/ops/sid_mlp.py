# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Optional BF16 Gate/Up + SwiGLU for two qualified NZ decode shapes.

Graph rewriting only replaces a single-use, bias-free linear + SwiGLU pair.
The dispatcher runs during capture. The actual ACL replay is Python-free.
"""

from __future__ import annotations

import logging
from functools import lru_cache

import torch
from torch.nn import functional as F

from ..sid_capture import active_decode

logger = logging.getLogger(__name__)
GATE_SHAPE = (12288, 2048)
DOWN_SHAPE = (2048, 6144)


def workspace_elements() -> int:
    # 20 cores, one slot for both projections at the largest tile size.
    return 20 * 2 * 128 * 256


@lru_cache(maxsize=1)
def extension():
    try:
        from vllm_gr_sid_mlp_ext import head
    except (ImportError, OSError, RuntimeError, AttributeError) as exc:
        logger.info("Optional Ascend SID MLP unavailable: %s", exc)
        return None
    return head if callable(head) else None


def qualifies(config) -> bool:
    options = (getattr(config, "additional_config", None) or {}).get("ascend_gr", {})
    if (
        not options.get("enable_sid_fastpaths")
        or options.get("enable_static_kernel")
        or options.get("enable_super_kernel")
    ):
        return False
    model = config.model_config
    hf = model.hf_text_config
    if (
        model.enforce_eager
        or model.quantization is not None
        or model.dtype != torch.bfloat16
        or hf.model_type != "qwen3"
        or getattr(hf, "hidden_size", None) != GATE_SHAPE[1]
        or getattr(hf, "intermediate_size", None) != DOWN_SHAPE[1]
        or getattr(config, "lora_config", None) is not None
    ):
        return False
    from vllm_gr.config import GRConfig
    from vllm_gr.config.models import TRIE_TABLE_FORMAT, runtime_constraint_table

    gr = GRConfig.from_vllm_config(config)
    table = runtime_constraint_table(gr)
    if not (
        table
        and table.enabled
        and table.format == TRIE_TABLE_FORMAT
        and gr.beam_graph_active
        and gr.constraint_depth in (3, 4)
        and any(
            b * w in (128, 512) and w in (32, 128)
            for b in gr.deployment.beam_batch_sizes
            for w in gr.deployment.beam_width
        )
    ):
        return False
    import os
    import torch_npu

    return (
        os.environ.get("TASK_QUEUE_ENABLE", "1") == "1"
        and torch.npu.get_device_name(torch.npu.current_device()) == "Ascend910B4"
        and torch_npu.__version__ == "2.10.0.post7"
        and torch_npu.utils.get_cann_version("CANN") == "9.3.0"
        and extension() is not None
    )


def _weights(model):
    from vllm.model_executor.models.qwen3 import Qwen3MLP

    for layer in model.modules():
        if type(layer) is Qwen3MLP:
            yield layer.gate_up_proj, GATE_SHAPE
            yield layer.down_proj, DOWN_SHAPE


@torch.no_grad()
def set_layout(model, *, nz: bool) -> bool:
    """Keep one weight per projection. Drained reload first returns to ND."""
    import torch_npu

    pairs = list(_weights(model))
    if not pairs or any(
        layer.bias is not None
        or tuple(layer.weight.shape) != shape
        or layer.weight.dtype != torch.bfloat16
        or not layer.weight.is_contiguous()
        or layer.weight.device.type != "npu"
        or layer.weight.storage_offset() != 0
        or torch_npu.get_npu_format(layer.weight) not in (0, 2, 29)
        for layer, shape in pairs
    ):
        return False
    # torch-npu 2.10 defaults to ND even for an explicit cast to NZ. Its
    # public config is write-only. Do not change layout policy for inference.
    enable = nz and torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT") == b"disable"
    if enable:
        torch.npu.config.allow_internal_format = True
    try:
        for layer, _ in pairs:
            weight = layer.weight
            target = 29 if nz else 2
            if (torch_npu.get_npu_format(weight) == 29) == nz:
                continue
            packed = torch_npu.npu_format_cast(weight.detach(), target)
            if (torch_npu.get_npu_format(packed) == 29) != nz:
                if nz:
                    set_layout(model, nz=False)
                    return False
                raise RuntimeError("Cannot restore SID weights before reload")
            weight.data = packed
        return True
    finally:
        if enable:
            torch.npu.config.allow_internal_format = False


def _gate(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    import torch_npu

    ctx = active_decode()
    if (
        ctx is not None
        and ctx.workspace is not None
        and x.ndim == 2
        and x.shape[0] in (128, 512)
        and x.shape[1] == GATE_SHAPE[1]
        and tuple(weight.shape) == GATE_SHAPE
        and x.device == weight.device == ctx.workspace.device
        and x.dtype == weight.dtype == torch.bfloat16
        and x.is_contiguous()
        and weight.is_contiguous()
        and x.storage_offset() == weight.storage_offset() == 0
        and torch_npu.get_npu_format(x) in (0, 2)
        and torch_npu.get_npu_format(weight) == 29
    ):
        head = extension()
        if head is not None:
            ctx.hits.add(f"mlp_{x.shape[0]}")
            return head(x, weight, ctx.workspace)
    return torch_npu.npu_swiglu(F.linear(x, weight), dim=-1)


def _fake(x, weight):
    return x.new_empty((x.shape[0], weight.shape[0] // 2))


@lru_cache(maxsize=1)
def register():
    from vllm.utils.torch_utils import direct_register_custom_op

    direct_register_custom_op(
        op_name="gr_ascend_sid_gate",
        op_func=_gate,
        fake_impl=_fake,
        mutates_args=[],
        dispatch_key="PrivateUse1",
    )
    return torch.ops.vllm.gr_ascend_sid_gate.default


def rewrite(graph, activation, replacement) -> int:
    """Match the non-quantized ATen graph. Leave other FX chains untouched."""
    aten = torch.ops.aten
    count = 0
    for node in list(graph.nodes):
        if node.op != "call_function" or node.target != activation:
            continue
        dim = node.args[1] if len(node.args) > 1 else node.kwargs.get("dim", -1)
        if dim not in (-1, 1):
            continue
        gate = node.args[0]
        if (
            not isinstance(gate, torch.fx.Node)
            or gate.op != "call_function"
            or len(gate.users) != 1
        ):
            continue
        tr = None
        if (
            gate.target == aten.linear.default
            and len(gate.args) >= 2
            and (len(gate.args) < 3 or gate.args[2] is None)
            and gate.kwargs.get("bias") is None
        ):
            x, w = gate.args[:2]
        elif gate.target in (aten.mm.default, aten.matmul.default):
            x, tr = gate.args
            if not isinstance(tr, torch.fx.Node) or tr.op != "call_function":
                continue
            if not (
                tr.target == aten.t.default
                or (tr.target == aten.permute.default and tuple(tr.args[1]) == (1, 0))
                or (tr.target == aten.transpose.int and tr.args[1:] in ((0, 1), (1, 0)))
            ):
                continue
            w = tr.args[0]
        else:
            continue
        if not isinstance(w, torch.fx.Node) or not isinstance(x, torch.fx.Node):
            continue
        weight = w.meta.get("val")
        inputs = x.meta.get("val")
        if (
            weight is None
            or inputs is None
            or inputs.ndim != 2
            or tuple(weight.shape) != GATE_SHAPE
            or weight.dtype != torch.bfloat16
            or inputs.dtype != torch.bfloat16
        ):
            continue
        node.target = replacement
        node.args = (x, w)
        node.kwargs = {}
        graph.erase_node(gate)
        if tr is not None and not tr.users:
            graph.erase_node(tr)
        count += 1
    return count
