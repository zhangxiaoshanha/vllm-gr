# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Short graph identity, reset, and fallback checks on host tensors."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


def _manager(steps, *, enabled=True, xllm=False, widths=None):
    pytest.importorskip("vllm")
    from vllm_gr.platforms.npu import acl_graph as m

    manager = m.AscendGraphManager.__new__(m.AscendGraphManager)
    manager.cols = 2
    manager.steps = steps
    manager.misses = 0
    manager.options = {}
    manager.device = torch.device("cpu")
    manager.sid_enabled = enabled
    manager.gr = SimpleNamespace(
        deployment=SimpleNamespace(beam_width=widths or (32,) * (steps + 1)),
        npu_xllm_beam_decision=xllm,
    )
    manager.runner = SimpleNamespace(
        kv_cache=SimpleNamespace(
            caches={f"layer{i}": torch.empty(2, 1, 1, 1, 128) for i in range(9)}
        ),
        vllm_config=SimpleNamespace(model_config=SimpleNamespace(max_model_len=512)),
        get_model=lambda: SimpleNamespace(modules=lambda: []),
    )
    manager.replays = {"decode": 0}
    manager.decode = {}
    manager.prefill = {}
    manager.piecewise = None
    manager._static_kernel_initialized = False

    def capture(entry, md):
        entry.graph = Mock()
        entry.output = torch.tensor([md.suffix_caches["layer0"][0].shape[-2]])

    manager._capture = capture
    return m, manager


@pytest.mark.parametrize(
    "options",
    [
        {"enabled": False},
        {"xllm": True},
        {"widths": (32, 16, 32)},
        {"widths": (32, 32)},
    ],
)
def test_full_bank_without_short_graphs(options):
    _, manager = _manager(2, **options)
    manager._capture_decode(1, 32)
    entry = manager.decode[1, 32]
    assert entry.ready and not entry.shorter and entry.suffix_bank.compact is None


@pytest.mark.parametrize("steps", [2, 3])
def test_short_graph_identity(steps):
    m, manager = _manager(steps)
    manager._capture_decode(1, 32)
    entry = manager.decode[1, 32]
    bank = entry.suffix_bank
    assert len(entry.shorter) == steps - 1
    assert bank.compact is not None
    params = SimpleNamespace(
        max_tokens=steps + 1, dynamic_beam_widths=None, per_parent_beam_widths=None
    )
    assert bank.history_for(params) is bank.compact
    params.per_parent_beam_widths = (32, 16)
    assert bank.history_for(params) is None
    params.per_parent_beam_widths = None
    params.max_tokens -= 1
    assert bank.history_for(params) is None
    inputs = torch.arange(32)
    for i in range(steps):
        md = m.BeamDecodeMetadata(
            torch.zeros(1, 1, dtype=torch.int32),
            torch.ones(1, dtype=torch.int32),
            bank.compact.views.get(i + 1, bank.caches),
            i,
        )
        assert manager._replay_decode(inputs, inputs, md).item() == i + 1
        assert entry.metadata.step_tensor.item() == i + 1
        md.suffix_caches = dict(md.suffix_caches)
        assert manager._replay_decode(inputs, inputs, md) is None
    assert manager.misses == steps
    manager._reset_graphs()
    for g in [entry, *entry.shorter.values()]:
        g.graph.replay.assert_called_once()
        g.graph.reset.assert_called_once()
