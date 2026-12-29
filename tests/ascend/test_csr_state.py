# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
from types import SimpleNamespace

import pytest
import torch

from vllm_gr.platforms.npu.candidates import AscendConstraintBackend, TrieCursor

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


def test_cursor_keeps_request_local_order_across_width_change():
    # Two requests of three input beams, K=2. Two children survive from the
    # same parent, a request-local permutation, and an invalid survivor.
    edges = torch.tensor([[8, 9], [1, 7], [5, 6], [20, 30], [40, 50], [60, 70]], dtype=torch.int32)
    ranks = torch.tensor([[5, 4, 1, 0, 2, 3], [1, 3, 4, 0, 2, 5]])

    def scores_view(batch, width, k):
        assert (batch, width, k) == (2, 3, 2)
        return None, None, ranks

    cursor = TrieCursor(edges=edges)
    cursor.advance(
        SimpleNamespace(scores_view=scores_view),
        torch.tensor([[True, True, True, False], [True, True, True, True]]),
    )
    ranks.zero_()
    edges.zero_()
    assert cursor.edges is None
    assert cursor.nodes.tolist() == [6, 5, 9, -1, 30, 50, 60, 20]


@pytest.mark.parametrize("depth", [3, 4, 5, 6])
@pytest.mark.parametrize("k", [0, 1, 4, 32, 128, 256, 257])
def test_cursor_dispatch_limits(depth, k):
    backend = SimpleNamespace(_trie_levels=[(None,) * depth])
    logits = SimpleNamespace(device=SimpleNamespace(type="npu"), numel=lambda: 800)
    supports = AscendConstraintBackend.supports_sparse
    assert supports(backend, logits, depth, k) == (depth in (5, 6) and 1 <= k <= 256)
    assert not supports(backend, torch.empty(4, 32), depth, k)
    assert not supports(backend, logits, depth + 1, k)
    logits.numel = lambda: 2**31
    assert not supports(backend, logits, depth, k)
    backend._trie_levels = []
    assert not supports(backend, logits, depth, k)
