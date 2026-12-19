# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Short graph identity, reset, and fallback checks on host tensors."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


@pytest.mark.parametrize("steps", [2, 3])
def test_short_graph_identity(steps, monkeypatch):
    pytest.importorskip("vllm")
    from vllm_gr.platforms.npu import acl_graph as m

    manager = m.AscendGraphManager.__new__(m.AscendGraphManager)
    manager.cols = 2
    manager.steps = steps
    manager.misses = 0
    manager.options = {}
    manager.device = torch.device("cpu")
    manager.sid_enabled = True
    manager.sid_workspace = None
    manager.gr = SimpleNamespace(
        deployment=SimpleNamespace(beam_width=(32,) * (steps + 1)), npu_xllm_beam_decision=False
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
    monkeypatch.setattr(torch, "npu", SimpleNamespace(get_soc_version=lambda: 220), raising=False)

    def capture(entry, md):
        entry.graph = Mock()
        entry.output = torch.tensor([md.suffix_caches["layer0"][0].shape[-2]])

    manager._capture = capture
    manager._capture_decode(1, 32)
    entry = manager.decode[1, 32]
    bank = entry.suffix_bank
    assert len(entry.shorter) == steps - 1
    inputs = torch.arange(32)
    for i in range(steps):
        md = m.BeamDecodeMetadata(
            torch.zeros(1, 1, dtype=torch.int32),
            torch.ones(1, dtype=torch.int32),
            bank.compact_caches.get(i + 1, bank.caches),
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
