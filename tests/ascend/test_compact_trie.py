# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Compare compact and full logits on identical fixed-depth catalog states."""

import numpy as np
import pytest
import torch

from vllm_gr.constraints.backend import BackendState, HostRoots, SelectionRequest
from vllm_gr.constraints.layout.trie import TrieLayout
from vllm_gr.platforms.npu.beam_state import PackedSuffixKV
from vllm_gr.platforms.npu.candidates import AscendConstraintBackend, StageProjection

_DEVICES = [
    pytest.param("cpu", marks=[pytest.mark.l1, pytest.mark.cpu_test]),
    pytest.param("npu:0", marks=[pytest.mark.l2, pytest.mark.npu_test]),
]


def _device(target: str) -> torch.device:
    if target != "cpu":
        pytest.importorskip("torch_npu")
        if not torch.npu.is_available():
            pytest.skip("No usable Ascend NPU")
    return torch.device(target)


def _layout(paths: list[tuple[int, ...]], vocab: int) -> TrieLayout:
    return TrieLayout.from_paths(
        np.array(sorted(paths), dtype=np.int32),
        vocab_size=vocab,
        tokenizer_digest="sha256:" + "a" * 64,
        artifact_digest="sha256:" + "b" * 64,
    )


@pytest.mark.parametrize("target", _DEVICES)  # type: ignore[misc]
@pytest.mark.parametrize("depth", [3, 4, 5, 6])  # type: ignore[misc]
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])  # type: ignore[misc]
def test_compact_trie_projection(target: str, depth: int, dtype: torch.dtype) -> None:
    device = _device(target)
    width, vocab = 4, 1024
    common = (0,) + tuple(range(7, 7 + depth - 2))
    paths = [
        (root, *common, token)
        for root, tokens in enumerate(((0, 501, 1023), (0, 501, 1001)))
        for token in tokens
    ]
    paths += [(root, 1023, *common[1:], 73) for root in (0, 1)]
    backend = AscendConstraintBackend(
        _layout(paths, vocab), device=device, max_top_k=width, max_rows=4, dtype=dtype
    )
    try:
        backend.prepare_stage_vocab(True)
        stage_vocab = backend.stage_vocab
        assert stage_vocab is not None and stage_vocab.vocab_size == 128
        weight = (torch.arange(vocab * 16).reshape(vocab, 16) % 43).to(device, dtype)
        projection = StageProjection(weight, stage_vocab)
        hidden = torch.eye(16, dtype=dtype, device=device)[:4]
        full = hidden @ weight.T
        prefixes = torch.tensor(
            [(*common, 0), (*common, 0), (1023, *common[1:], 0), (999, *common[1:], 0)],
            dtype=torch.int32,
            device=device,
        )
        temps = torch.tensor([0.0, 0.5, 1.0, 2.0], device=device)
        for step in range(depth):
            request = SelectionRequest(prefixes, temps, step, width, HostRoots((0, 1, 0, 1)))
            reference = backend.select_request(full, request)
            compact = projection.compute_logits(hidden, step)
            result = backend.select_request(compact, request)
            for field in ("token_ids", "valid_mask", "logprobs"):
                torch.testing.assert_close(
                    getattr(result, field).cpu(), getattr(reference, field).cpu(), rtol=0, atol=0
                )
        assert not result.valid_mask[-1].any()
        projection.close()
    finally:
        backend.close()
    assert backend.state is BackendState.CLOSED


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_compact_trie_disabled_when_no_savings() -> None:
    layout = _layout([(0, x, 0, 0, 0) for x in range(128)], 128)
    backend = AscendConstraintBackend(layout, device=torch.device("cpu"), max_top_k=4, max_rows=4)
    try:
        backend.prepare_stage_vocab(True)
        assert backend.stage_vocab is None
        assert not backend.info.capabilities.sliced_logits
    finally:
        backend.close()


@pytest.mark.parametrize("target", _DEVICES)  # type: ignore[misc]
def test_separate_kv_reorder_reuses_one_plane(target: str) -> None:
    device = _device(target)
    bank = PackedSuffixKV(("first", "second"), 2, 4, 2, 3, 4, device=device, dtype=torch.float32)
    data = torch.arange(bank.storage.numel(), dtype=torch.float32).reshape(bank.storage.shape)
    bank.storage.copy_(data)
    scratch = bank.new_scratch(separate_kv=True)
    assert 2 * scratch.numel() == bank.storage.numel()
    addr = bank.storage.data_ptr()
    parents = torch.tensor([[3, 1, 3, 0], [0, 2, 1, 1]])
    expected = torch.stack(
        [data[:, :, i].index_select(2, row) for i, row in enumerate(parents)], dim=2
    )
    bank.reorder_to(bank, parents.to(device), scratch)
    assert bank.storage.data_ptr() == addr
    torch.testing.assert_close(bank.storage.cpu(), expected)
