# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Per-capture bindings. Never persist a model or an NPU tensor in a process global."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar

import torch


_ACTIVE: ContextVar[DecodeBindings | None] = ContextVar("ascend_sid_decode", default=None)


def active_decode():
    return _ACTIVE.get()


class DecodeBindings:
    """Match a fused QKV producer to its own attention consumer by storage identity."""

    def __init__(self, model, metadata, workspace):
        self.metadata = metadata
        self.workspace = workspace
        self.weights = {}
        self.pending = {}
        self.hits = set()
        for mod in model.modules():
            name = getattr(getattr(mod, "attn", None), "layer_name", None)
            if name not in metadata.suffix_caches:
                continue
            q = getattr(getattr(mod, "q_norm", None), "weight", None)
            k = getattr(getattr(mod, "k_norm", None), "weight", None)
            if q is not None and k is not None:
                key = (q.data_ptr(), k.data_ptr())
                # Shared norm weights do not identify a unique layer.
                self.weights[key] = None if key in self.weights else name

    def destination(self, q_weight, k_weight, x, kv_size):
        layer = self.weights.get((q_weight.data_ptr(), k_weight.data_ptr()))
        if layer is None:
            return None
        step = self.metadata.step_tensor
        if (
            step is None
            or step.device != x.device
            or step.dtype != torch.int32
            or step.shape != (1,)
            or self.metadata.beam_slots is None
        ):
            return None
        k, v = self.metadata.suffix_caches[layer]
        b, w, h, steps, d = k.shape
        if (
            v.shape != k.shape
            or x.shape[0] != b * w
            or kv_size != h * d
            or d != 128
            or not k.is_contiguous()
            or not v.is_contiguous()
            or abs(k.data_ptr() - v.data_ptr()) < k.numel() * k.element_size()
            or k.device != x.device
            or v.device != x.device
            or k.dtype != x.dtype
            or v.dtype != x.dtype
            or k.numel() >= 2**31
        ):
            return None
        return layer, k, v, self.metadata.step_tensor

    def consume(self, layer, query, key, value):
        expected = self.pending.pop(layer, None)
        return expected == (query.data_ptr(), key.data_ptr(), value.data_ptr())


@contextmanager
def bind_decode(bindings):
    token = _ACTIVE.set(bindings)
    try:
        yield
    finally:
        _ACTIVE.reset(token)
