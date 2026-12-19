# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Shape selection, disjointness, graph ownership and optional MLP fallback."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from vllm_gr.platforms.npu.sid_plan import compact_views, expansion, fixed_schedule, supported_bank
from vllm_gr.platforms.npu.sid_capture import DecodeBindings, bind_decode, active_decode
from vllm_gr.platforms.npu.ops import sid_mlp

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


@pytest.mark.parametrize("steps", [2, 3])
def test_disjoint_expansion(steps):
    for layers in range(1, 161):
        plan = expansion(layers, steps)
        if plan is None:
            assert layers < 4
            continue
        planes = layers * 2
        cursor = 0
        for lo, hi in plan.bands:
            assert cursor == lo < hi and steps * hi <= planes + (steps - 1) * lo
            cursor = hi
        assert cursor + plan.tail == planes
        assert plan.tail * (steps - 1) <= cursor
        if layers == 28:
            assert plan.tail == (7 if steps == 2 else 8)


@pytest.mark.parametrize("steps", [2, 3])
@pytest.mark.parametrize("layers,heads", [(6, 1), (11, 3), (28, 8), (36, 4)])
def test_one_bank_with_dynamic_geometry(steps, layers, heads):
    shape = (2, layers, 1, 32, heads, steps, 128)
    assert supported_bank(shape)
    bank = torch.empty(shape, dtype=torch.bfloat16)
    names = tuple(range(layers))
    views = compact_views(bank, names, expansion(layers, steps))
    for live, by_layer in views.items():
        for layer in names:
            k, v = by_layer[layer]
            assert k.shape == v.shape == (1, 32, heads, live, 128)
            assert k.is_contiguous() and v.is_contiguous()
            assert (
                k.untyped_storage().data_ptr() == v.untyped_storage().data_ptr() == bank.data_ptr()
            )
            assert k.data_ptr() != v.data_ptr()
    if steps == 3:
        assert views[1][0][0].storage_offset() == 0
    assert views[steps - 1][0][0].storage_offset() == bank.numel() // steps


def test_unsupported_schedule_and_geometry():
    assert fixed_schedule(32, None, None)
    assert fixed_schedule(32, (32, 32), (32, 32))
    assert not fixed_schedule(32, (32, 16), None)
    assert not fixed_schedule(128, None, (128, 32))
    for shape in [
        (2, 28, 1, 32, 8, 3, 64),
        (2, 28, 1, 16, 8, 3, 128),
        (2, 28, 1, 128, 8, 4, 128),
        (2, 28, 65536, 128, 8, 3, 128),
        (2, 28, 1, 32, 0, 3, 128),
    ]:
        assert not supported_bank(shape)


def test_binding_restored_on_error():
    assert active_decode() is None
    model = SimpleNamespace(modules=lambda: [])
    with pytest.raises(RuntimeError, match="injected"):
        with bind_decode(DecodeBindings(model, None, None)):
            assert active_decode() is not None
            with bind_decode(None):
                assert active_decode() is None
            assert active_decode() is not None
            raise RuntimeError("injected")
    assert active_decode() is None


def test_unambiguous_bindings():
    q, k = torch.ones(128), torch.ones(128)
    layer = SimpleNamespace(
        attn=SimpleNamespace(layer_name="a"),
        q_norm=SimpleNamespace(weight=q),
        k_norm=SimpleNamespace(weight=k),
    )
    shape = (1, 32, 4, 2, 128)
    md = SimpleNamespace(
        suffix_caches={"a": (torch.empty(shape), torch.empty(shape))},
        step_tensor=torch.ones(1, dtype=torch.int32),
        beam_slots=torch.zeros(1, dtype=torch.int32),
    )
    x = torch.empty(32, 1536)
    bindings = DecodeBindings(SimpleNamespace(modules=lambda: [layer]), md, None)
    assert bindings.destination(q, k, x, 512)[0] == "a"
    assert bindings.destination(q, k, x, 1024) is None
    ambiguous = DecodeBindings(SimpleNamespace(modules=lambda: [layer, layer]), md, None)
    assert ambiguous.destination(q, k, x, 512) is None


@pytest.mark.parametrize(
    "shape,dim,shared,expected",
    [
        ((12288, 2048), -1, False, 1),
        ((12288, 2048), 0, False, 0),
        ((12288, 2048), -1, True, 0),
        ((8192, 2048), -1, False, 0),
    ],
)
@pytest.mark.parametrize("product", [torch.ops.aten.mm.default, torch.ops.aten.matmul.default])
def test_exact_swiglu_chain(shape, dim, shared, expected, product):
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    w = graph.placeholder("w")
    x.meta["val"] = torch.empty((128, shape[1]), device="meta", dtype=torch.bfloat16)
    w.meta["val"] = torch.empty(shape, device="meta", dtype=torch.bfloat16)
    t = graph.call_function(torch.ops.aten.t.default, (w,))
    mm = graph.call_function(product, (x, t))
    activation = graph.call_function(torch.neg, (mm, dim))
    graph.output((activation, mm) if shared else activation)
    assert sid_mlp.rewrite(graph, torch.neg, torch.add) == expected
    graph.lint()
    if expected:
        assert activation.args == (x, w) and activation.target is torch.add
        assert list(graph.nodes)[2] is activation
    else:
        assert activation.target is torch.neg


def test_option_off_does_not_need_runtime():
    assert not sid_mlp.qualifies(SimpleNamespace(additional_config={}))


@pytest.mark.parametrize("initial", [True, False])
@pytest.mark.parametrize("failure", [False, True])
def test_nz_cast_restores_worker_policy(monkeypatch, initial, failure):
    import sys

    config = SimpleNamespace(allow_internal_format=initial)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(config=config), raising=False)
    weight = SimpleNamespace(
        shape=(16, 16),
        dtype=torch.bfloat16,
        device=SimpleNamespace(type="npu"),
        is_contiguous=lambda: True,
        storage_offset=lambda: 0,
        detach=lambda: weight,
        fmt=2,
    )
    layer = SimpleNamespace(bias=None, weight=weight)
    monkeypatch.setattr(sid_mlp, "_weights", lambda model: [(layer, weight.shape)])

    def cast(tensor, target):
        assert config.allow_internal_format and target == 29
        if failure:
            raise RuntimeError("cast failed")
        return SimpleNamespace(fmt=target)

    def read_option(key):
        assert key == "ALLOW_INTERNAL_FORMAT"
        return b"enable" if config.allow_internal_format else b"disable"

    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(
            _C=SimpleNamespace(_npu_getOption=read_option),
            npu_format_cast=cast,
            get_npu_format=lambda t: t.fmt,
        ),
    )
    if failure:
        with pytest.raises(RuntimeError, match="cast failed"):
            sid_mlp.set_layout(None, nz=True)
    else:
        assert sid_mlp.set_layout(None, nz=True)
        assert weight.data.fmt == 29
    assert config.allow_internal_format is initial
