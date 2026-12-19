# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Compare the single-sort device path against the stock selector."""

import os
from types import SimpleNamespace

import pytest
import torch

from tests.ascend.test_compact_trie import _layout
from vllm_gr.platforms.npu.candidates import AscendConstraintBackend, _select_trie

pytestmark = [pytest.mark.l2, pytest.mark.npu_test]


@pytest.mark.parametrize("depth", [3, 4])
@pytest.mark.parametrize("k", [1, 4, 32])
def test_narrow_trie(monkeypatch, depth, k):
    interpreted = os.getenv("TRITON_INTERPRET") == "1"
    if not interpreted:
        pytest.importorskip("torch_npu")
        if not torch.npu.is_available():
            pytest.skip("Requires Ascend")
    pytest.importorskip("triton")
    from vllm_gr.platforms.npu.ops import narrow_trie

    if interpreted:
        monkeypatch.setattr(narrow_trie, "_cores", lambda _: 1)
    device = torch.device("cpu" if interpreted else "npu:0")
    prefix = (7, 9) if depth == 3 else (7, 9, 12)
    paths = [(0, *prefix, t) for t in (0, 4, 777)] + [(0, 8, *prefix[1:], 10)]
    backend = AscendConstraintBackend(_layout(paths, 1024), device=device, max_top_k=k, max_rows=5)
    try:
        backend.prepare_stage_vocab(True)
        vocab = backend.stage_vocab
        levels = backend._trie_levels[0]
        # All equal, invalid prefix, NaN, +/-inf, padded width, and a partial row tile.
        x = torch.ones((5, vocab.vocab_size), device=device)
        x[2, 0] = float("nan")
        x[3, 0] = float("inf")
        x[4, :] = -float("inf")
        ids = torch.tensor(
            [prefix, (6, *prefix[1:]), prefix, prefix, prefix], device=device, dtype=torch.int32
        )
        for step in range(depth):
            md = SimpleNamespace(
                current_step=step,
                top_k=k,
                prefix_token_ids=ids[:, :step],
                temperatures=torch.tensor([0.7, 1.0, 0.0, 0.3, 1.0], device=device),
            )
            ref = _select_trie(x, md, levels, vocab)
            tokens, scores, valid = narrow_trie.select_narrow_trie(x, md, levels, vocab)
            assert torch.equal(tokens, ref.token_ids)
            assert torch.equal(valid, ref.valid_mask)
            torch.testing.assert_close(
                scores, ref.logprobs, atol=1e-6 if interpreted else 0, rtol=0
            )
    finally:
        backend.close()
