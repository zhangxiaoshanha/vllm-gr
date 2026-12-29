# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
import pytest
import torch

from tests.ascend.test_compact_trie import _layout
from vllm_gr.constraints.backend import ConstraintMetadata
from vllm_gr.platforms.npu.candidates import AscendConstraintBackend, _select_trie
from vllm_gr.platforms.npu.ops.experimental_csr import advance, select

pytestmark = [pytest.mark.l2, pytest.mark.npu_test]


@pytest.mark.parametrize("depth", [5, 6])
@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("k", [1, 2, 4, 5, 32, 128, 256])
def test_csr(depth, compact, k):
    import torch_npu  # noqa: F401

    dev = torch.device("npu:0")
    rows = 16
    paths = [
        (0, a, *([11] * (depth - 2)), t) for a in range(4) for t in range(257 if a == 0 else a)
    ]
    backend = AscendConstraintBackend(_layout(paths, 1024), device=dev, max_top_k=k, max_rows=rows)
    try:
        backend.prepare_stage_vocab(compact)
        proj = backend.stage_vocab if compact else None
        if compact:
            assert proj is not None
        width = proj.vocab_size if proj else 1024
        levels = backend._trie_levels[0]
        nodes = torch.zeros(rows, dtype=torch.int32, device=dev)
        prefix = torch.zeros((rows, depth), dtype=torch.int32, device=dev)
        temps = torch.tensor([0.0, 0.7, 1.0, 0.3] * 4, device=dev)
        parents = torch.tensor([0, 0, 2, 1] * 4, device=dev)
        torch.manual_seed(43)
        for s in range(depth):
            x = torch.ones((rows, width), device=dev)
            if s + 1 == depth:
                x = torch.randn_like(x)
                x[0, :] = 1
                x[0, 0] = float("nan")
                x[0, 64] = x[0, 128] = 5
                x[4, :] = -float("inf")
                x[8, 2] = float("inf")
                nodes[-1] = -1
                prefix[-1, 0] = 999
            meta = ConstraintMetadata(prefix, temps, s, k)
            ref = _select_trie(x, meta, levels, proj)
            out, edges = select(x, nodes, levels, meta, proj)
            assert torch.equal(out.valid_mask, ref.valid_mask), s
            assert torch.equal(out.token_ids, ref.token_ids), s
            torch.testing.assert_close(out.logprobs, ref.logprobs, rtol=0, atol=0, equal_nan=True)
            if s + 1 < depth:
                slots = (
                    torch.arange(rows, device=dev) % min(k, 4)
                    if s == 0
                    else torch.zeros_like(parents)
                )
                if s:
                    parents = torch.arange(rows, device=dev)
                nodes = advance(edges, parents, slots)
                prefix = prefix.index_select(0, parents)
                prefix[:, s] = out.token_ids.flatten().index_select(0, parents * k + slots)
    finally:
        backend.close()
