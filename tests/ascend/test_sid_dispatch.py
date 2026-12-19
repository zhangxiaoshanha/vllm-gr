# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Dispatch smoke tests with no device library installed."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest
import torch

from vllm_gr.platforms.npu.ops import sid_mlp, xattention
from vllm_gr.platforms.npu.sid_capture import bind_decode

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def test_gate_prefill_and_decode(monkeypatch):
    calls = []

    def fused(x, w, workspace):
        calls.append(x.shape[0])
        return torch.empty((x.shape[0], 6144), device=x.device, dtype=x.dtype)

    monkeypatch.setattr(sid_mlp, "extension", lambda: fused)
    w = torch.empty((12288, 2048), device="meta", dtype=torch.bfloat16)
    native = []

    def swiglu(y, dim):
        native.append(y.shape[0])
        return y.chunk(2, dim=dim)[0]

    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(npu_swiglu=swiglu, get_npu_format=lambda x: 29 if x is w else 2),
    )
    ctx = SimpleNamespace(workspace=w.new_empty(1), hits=set())
    # Prefill and decode have the same size at W=32, B=4.
    x = w.new_empty((128, 2048))
    assert sid_mlp._gate(x, w).shape == (128, 6144)
    with bind_decode(ctx):
        for rows in [32, 128, 512, 256]:
            assert sid_mlp._gate(w.new_empty((rows, 2048)), w).shape == (rows, 6144)
        assert sid_mlp._gate(x, w.clone()).shape == (128, 6144)
        monkeypatch.setattr(sid_mlp, "extension", lambda: None)
        assert sid_mlp._gate(x, w).shape == (128, 6144)
    assert calls == [128, 512] and native == [128, 32, 256, 128, 128]
    assert ctx.hits == {"mlp_128", "mlp_512"}


def test_attention_no_duplicate_write_or_launch_retry(monkeypatch):
    from vllm_gr.ops.npu import _xattention_out

    events = []
    x = torch.empty(2, 2, 128)
    k = torch.empty(2, 1, 128)
    suffix = torch.empty(1, 2, 1, 2, 128)
    args = (
        x,
        k,
        k.clone(),
        torch.empty(2, 1, 1, 1, 128),
        torch.zeros((1, 1), dtype=torch.int32),
        torch.ones(1, dtype=torch.int32),
        suffix,
        suffix.clone(),
        0,
        0.125,
    )
    out = torch.empty_like(x)

    def stock(*args):
        events.append("stock")
        return x

    def direct(*args):
        events.append("out")
        assert args[-1] is out

    ops = SimpleNamespace(x_attention=stock, cache_unshared_kv=lambda *a: events.append("cache"))
    monkeypatch.setattr(xattention, "_custom_ops", lambda: ops)
    monkeypatch.setattr(_xattention_out, "get_x_attention_out", lambda _: direct)
    assert xattention.xattention_decode(*args, out=out, appended=True) is out
    assert events == ["out"]
    assert xattention.xattention_decode(*args, out=x) is x
    assert events == ["out", "cache", "stock"]

    def fail(*args):
        raise RuntimeError("after enqueue")

    monkeypatch.setattr(_xattention_out, "get_x_attention_out", lambda _: fail)
    with pytest.raises(RuntimeError, match="after enqueue"):
        xattention.xattention_decode(*args, out=out, appended=True)
    assert events == ["out", "cache", "stock"]
