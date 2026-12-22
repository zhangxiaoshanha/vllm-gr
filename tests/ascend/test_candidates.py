# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Host oracles for the Ascend candidate and stage projection contracts."""

from __future__ import annotations

from types import ModuleType, SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from tests.ascend.sid_reference import SIDReference
from tests.helpers.npu import require_npu
from vllm_gr.constraints.artifact_compiler import ConstraintTableArtifactCompiler
from vllm_gr.constraints.backend import (
    INVALID_LOGIT,
    BackendState,
    ConstraintMetadata,
    ConstraintOutput,
    HostRoots,
    SelectionRequest,
)
from vllm_gr.constraints.json_compiler import compile_relations_json
from vllm_gr.ops.npu import rec_constrained_topk as _rec_topk
from vllm_gr.ops.npu.rec_constrained_topk import rec_constrained_topk_npu
from vllm_gr.platforms.npu.candidates import (
    AscendConstraintBackend,
    StageProjection,
    build_sid_stage_vocab,
    npu_trie_arrays,
    select_sid_stage_candidates,
    select_unconstrained_candidates,
)


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_unconstrained_candidates_normalize_over_full_finite_vocab() -> None:
    logits = torch.tensor([[1.0, 3.0, 3.0, -2.0, float("nan")], [float("inf")] * 5])
    result = select_unconstrained_candidates(logits, torch.tensor([0.0, 1.0]), 6)
    assert result.token_ids.tolist() == [[1, 2, 0, 3, 0, 0], [0] * 6]
    assert result.valid_mask.tolist() == [[True] * 4 + [False] * 2, [False] * 6]
    expected = logits[0, :4].log_softmax(dim=-1)
    torch.testing.assert_close(result.logprobs[0, :4], expected[torch.tensor([1, 2, 0, 3])])
    assert torch.isneginf(result.logprobs[~result.valid_mask]).all()


@pytest.mark.parametrize("temperature", [1e-40, 3e38])  # type: ignore[misc]
@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_unconstrained_extreme_temperatures_keep_finite_maximum(temperature: float) -> None:
    logits = torch.tensor([[2.0, 1.0, 2.0, -3e38]], dtype=torch.float32)
    result = select_unconstrained_candidates(logits, torch.tensor([temperature]), 4)
    assert result.token_ids[0, :2].tolist() == [0, 2]
    assert result.valid_mask[0, :2].all()
    assert torch.isfinite(result.logprobs[0, :2]).all()


class _SIDTokenizer:
    def get_vocab(self) -> dict[str, int]:
        return {
            "<s_a_8>": 11,
            "<s_a_1>": 6,
            "<s_b_0>": 2,
            "<s_c_0>": 4,
            "<s_c_1>": 8,
            "<s_c_2>": 3,
            "other": 9,
        }


@pytest.mark.parametrize(  # type: ignore[misc]
    "scale,soft_cap", [(1.0, None), (2.0, None), (1.0, 2.0), (0.5, 2.0)]
)
@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_sid_stage_projection_and_full_logits_match_without_padding_mass(
    scale: float, soft_cap: float | None
) -> None:
    vocab = build_sid_stage_vocab(_SIDTokenizer(), 16, "cpu")
    assert [ids.tolist() for ids in vocab.stage_token_ids] == [[6, 11], [2], [3, 4, 8]]
    weight = torch.randn(16, 4, generator=torch.Generator().manual_seed(557))
    bias = torch.randn(16, generator=torch.Generator().manual_seed(17))
    hidden = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    model = cast(
        torch.nn.Module,
        SimpleNamespace(
            lm_head=SimpleNamespace(weight=weight, bias=bias),
            logits_processor=SimpleNamespace(scale=scale, soft_cap=soft_cap, head_dtype=None),
        ),
    )
    projection = StageProjection.from_model(model, vocab)
    full = torch.nn.functional.linear(hidden, weight, bias)
    if soft_cap is not None:
        full = torch.tanh(full / soft_cap) * soft_cap
    full *= scale
    for stage, ids in enumerate(vocab.stage_token_ids):
        compact = projection.compute_logits(hidden, stage)
        torch.testing.assert_close(compact[:, : ids.numel()], full.index_select(1, ids))
        assert torch.isneginf(compact[:, ids.numel() :]).all()
        temps = torch.ones(2)
        full_result = select_sid_stage_candidates(full, temps, 4, stage, vocab)
        # Padding is deliberately large to prove it is not normalized.
        compact[:, ids.numel() :] = 1000
        compact_result = select_sid_stage_candidates(
            compact, temps, 4, stage, vocab, compact_logits=True
        )
        torch.testing.assert_close(full_result.token_ids, compact_result.token_ids)
        torch.testing.assert_close(full_result.valid_mask, compact_result.valid_mask)
        torch.testing.assert_close(full_result.logprobs, compact_result.logprobs)
    # Equal logits in stage C are sorted by global token ID.
    tied = select_sid_stage_candidates(torch.zeros(1, 16), torch.ones(1), 4, 2, vocab)
    assert tied.token_ids.tolist() == [[3, 4, 8, 0]]


_ROOTS = [
    [(11, 7, 101), (11, 7, 211), (53, 137, 221)],
    [(11, 7, 0), (11, 7, 451), (237, 399, 499)],
    [(11, 6, 7), (33, 21, 501)],
]


class _TableTokenizer:
    def convert_tokens_to_ids(self, tokens: list[str]) -> list[int]:
        return [int(token) for token in tokens]


def _table() -> Any:
    return ConstraintTableArtifactCompiler(
        _TableTokenizer(), 512, tokenizer_digest="sha256:" + "b" * 64
    ).compile_tries(
        [
            compile_relations_json([[str(token) for token in triple] for triple in root])
            for root in _ROOTS
        ]
    )


def _fused_candidate_set_op(
    logits: torch.Tensor,
    sequence_group: torch.Tensor,
    first_token_ids: torch.Tensor,
    offsets1: torch.Tensor,
    values1: torch.Tensor,
    pair_keys: torch.Tensor,
    offsets2: torch.Tensor,
    values2: torch.Tensor,
    temperatures: torch.Tensor,
    step: int,
    top_k: int,
    max_prefix1_degree: int,
    max_prefix2_degree: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stand-in for native ABI, independently enumerating each legal bucket."""
    del max_prefix1_degree, max_prefix2_degree
    assert logits.dtype == torch.float32  # BF16 input must be widened.
    token_ids = torch.full((logits.shape[0], top_k), -1, dtype=torch.int32)
    logprobs = torch.full((logits.shape[0], top_k), INVALID_LOGIT, dtype=torch.float32)
    for row, prefix in enumerate(sequence_group[:, 0].tolist()):
        if step == 0:
            candidates = first_token_ids.tolist()
        elif step == 1:
            candidates = (
                values1[int(offsets1[prefix[0]]) : int(offsets1[prefix[0] + 1])].tolist()
                if 0 <= prefix[0] < logits.shape[1]
                else []
            )
        else:
            key = prefix[0] * logits.shape[1] + prefix[1]
            key_list = pair_keys.tolist()
            if (
                0 <= prefix[0] < logits.shape[1]
                and 0 <= prefix[1] < logits.shape[1]
                and key in key_list
            ):
                index = key_list.index(key)
                candidates = values2[int(offsets2[index]) : int(offsets2[index + 1])].tolist()
            else:
                candidates = []
        if candidates:
            temp = float(temperatures[0 if temperatures.numel() == 1 else row]) or 1.0
            scores = (logits[row, candidates] / temp).log_softmax(dim=-1)
            order = torch.argsort(scores, descending=True, stable=True)[:top_k]
            count = order.numel()
            token_ids[row, :count] = torch.tensor(candidates, dtype=torch.int32)[order]
            logprobs[row, :count] = scores[order]
    return token_ids, logprobs


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_root_rebasing_keeps_artifact_immutable() -> None:
    table = _table()
    before = tuple(getattr(table, name).tobytes() for name in table.tensor_names)
    for root, triples in enumerate(_ROOTS):
        first, offsets1, values1, keys, offsets2, values2 = npu_trie_arrays(table, root)
        assert first.tolist() == sorted({triple[0] for triple in triples})
        assert offsets1[0] == offsets2[0] == 0
        assert offsets1[-1] == values1.size == keys.size
        assert offsets2[-1] == values2.size
        assert np.all(keys < table.metadata.vocab_size**2)
    assert tuple(getattr(table, name).tobytes() for name in table.tensor_names) == before


@pytest.mark.parametrize("compact", [False, True])  # type: ignore[misc]
@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_constraint_profile_widens_full_decode_batch(
    compact: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vllm_gr.config import GRConfig
    from vllm_gr.platforms.npu import candidates
    from vllm_gr.platforms.npu.ops.warmup import _profile_constraint_selection

    calls = []
    windows: list[int] = []
    score = candidates.score_selected_tokens

    def observe_scores(window: torch.Tensor, *args: Any) -> torch.Tensor:
        windows.append(window.shape[1])
        return score(window, *args)

    def observe(logits: torch.Tensor, *args: Any) -> tuple[torch.Tensor, torch.Tensor]:
        calls.append((logits.shape, logits.dtype))
        return _fused_candidate_set_op(logits, *args)

    device = torch.device("cpu")
    # The widest unpadded stage still uses dense scoring, unlike the full head.
    table = ConstraintTableArtifactCompiler(
        _TableTokenizer(), 12288, tokenizer_digest="sha256:" + "b" * 64
    ).compile_catalog([[str(i // 64), str(i + 128), "9000"] for i in range(8192)])
    backend = AscendConstraintBackend(table, device=device, max_top_k=4, max_rows=16, op=observe)
    backend.prepare_stage_vocab(compact)
    if compact:
        model = SimpleNamespace(
            lm_head=torch.nn.Linear(2, 12288, bias=False, dtype=torch.bfloat16),
            logits_processor=SimpleNamespace(scale=1.0, soft_cap=None),
        )
        backend.refresh_stage_projection(cast(Any, model))
    calls.clear()
    monkeypatch.setattr(candidates, "score_selected_tokens", observe_scores)
    runner = SimpleNamespace(
        device=device,
        beam_execution=SimpleNamespace(gr_config=GRConfig(beam_max_width=4)),
        vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(
                head_dtype=None, dtype=torch.bfloat16, get_vocab_size=lambda: 12288
            )
        ),
    )
    _profile_constraint_selection(runner, backend)
    expected = [((16, 12288), torch.float32)]
    if compact:
        expected.extend([((16, 8320), torch.float32)] * 3)
    assert calls == expected
    assert windows == ([12288, 128, 8192, 1] if compact else [12288])
    backend.close()


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_wider_trie_reload_keeps_active_projection_on_allocation_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("vllm")
    from vllm_gr.platforms.npu.beam_runner import prepare_constraint_backend
    from vllm_gr.v1.worker import hot_update

    device = torch.device("cpu")
    model = SimpleNamespace(
        lm_head=torch.nn.Linear(2, 512, bias=False, dtype=torch.bfloat16),
        logits_processor=SimpleNamespace(scale=1.0, soft_cap=None),
    )
    runner = SimpleNamespace(device=device, get_model=lambda: model)

    def backend(size: int) -> AscendConstraintBackend:
        table = ConstraintTableArtifactCompiler(
            _TableTokenizer(), 512, tokenizer_digest="sha256:" + "b" * 64
        ).compile_tries([compile_relations_json([[str(i), "7", "9"] for i in range(size)])])
        return AscendConstraintBackend(
            table, device=device, max_top_k=4, max_rows=16, op=_fused_candidate_set_op
        )

    tables = hot_update.versioned_constraint_table(
        runner,
        backend(4),
        prepare_backend=lambda r, b: prepare_constraint_backend(r, b, stage_lm_head=True),
    )
    assert tables.get().stage_projection.vocab_size == 128
    replacement = backend(128)
    monkeypatch.setattr(hot_update, "_load_trie", lambda *_: replacement)
    active = tables.reload("wider", "v2")
    assert active.stage_projection.vocab_size == 256

    def out_of_memory(*args: Any) -> None:
        raise torch.OutOfMemoryError("projection allocation failed")

    replacement = backend(256)
    monkeypatch.setattr(replacement, "refresh_stage_projection", out_of_memory)
    with pytest.raises(torch.OutOfMemoryError, match="projection allocation"):
        tables.reload("too-large", "v3")
    assert replacement.state is BackendState.CLOSED
    assert tables.get() is active and tables.version == "v2"
    logits = active.stage_projection.compute_logits(torch.ones(1, 2, dtype=torch.bfloat16), 0)
    metadata = ConstraintMetadata(torch.zeros(1, 3, dtype=torch.int32), torch.ones(1), 0, 4)
    assert active.select_for_rows(logits, metadata, (0,)).valid_mask.all()

    replacement = backend(384)
    assert tables.reload("full", "v4").stage_projection is None
    tables.close()


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_reload_checks_scoring_capacity_before_publication(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("vllm")
    from vllm_gr.config import GRConfig
    from vllm_gr.config.models import (
        ConstraintConfig,
        ConstraintMode,
        ConstraintTableSpec,
    )
    from vllm_gr.platforms.npu import candidates
    from vllm_gr.platforms.npu.model_runner import AscendModelRunner
    from vllm_gr.v1.worker import hot_update

    device = torch.device("cpu")
    rows = 16
    compiler = ConstraintTableArtifactCompiler(
        _TableTokenizer(), 12288, tokenizer_digest="sha256:" + "b" * 64
    )
    catalog = [[str(i % 128), str(128 + i), str(128 + i)] for i in range(8193)]

    def backend() -> AscendConstraintBackend:
        return AscendConstraintBackend(
            compiler.compile_catalog(catalog),
            device=device,
            max_top_k=4,
            max_rows=rows,
            op=_fused_candidate_set_op,
        )

    initial = backend()
    # Both heads pad to 8320. Only the second stage crosses into dense scoring.
    catalog[-1][1] = "8319"
    replacement = backend()
    config = SimpleNamespace(
        additional_config={},
        model_config=SimpleNamespace(
            dtype=torch.bfloat16, head_dtype=None, enforce_eager=True, get_vocab_size=lambda: 12288
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=rows),
    )
    runner: Any = AscendModelRunner(cast(Any, config), device)
    runner.model = SimpleNamespace(
        lm_head=torch.nn.Linear(2, 12288, bias=False, dtype=torch.bfloat16),
        logits_processor=SimpleNamespace(scale=1.0, soft_cap=None),
    )
    runner.synchronize = Mock()
    spec = ConstraintTableSpec(
        path="/tmp/table.safetensors",
        enabled=True,
        max_top_k=4,
        artifact_digest="sha256:" + "a" * 64,
        tokenizer_digest="sha256:" + "b" * 64,
    )
    GRConfig(
        beam_max_width=4, constraint=ConstraintConfig(ConstraintMode.TABLE, spec)
    ).write_to_vllm_config(config)
    monkeypatch.setattr(StageProjection, "supports", lambda _: True)
    monkeypatch.setattr("vllm_gr.v1.worker.runner.initialize_gr_attention", lambda _: None)
    monkeypatch.setattr(
        "vllm_gr.constraints.loader.load_constraint_backend", lambda *a, **kw: initial
    )
    monkeypatch.setattr(hot_update, "_load_trie", lambda *_: replacement)
    runner._initialize_gr()
    tables = runner.constraint_backend
    version = tables.version
    score = candidates.score_selected_tokens
    widths: list[int] = []
    fail_dense = True

    def check_capacity(window: torch.Tensor, *args: Any) -> torch.Tensor:
        if window.shape[0] == rows:
            assert tables.current is initial
            widths.append(window.shape[1])
            if fail_dense and window.shape[1] == 8192:
                raise torch.OutOfMemoryError("dense scoring allocation failed")
        return score(window, *args)

    monkeypatch.setattr(candidates, "score_selected_tokens", check_capacity)
    try:
        assert initial.stage_projection is not None and initial.stage_projection.vocab_size == 8320
        assert initial.stage_vocab is not None
        assert [ids.numel() for ids in initial.stage_vocab.stage_token_ids] == [128, 8193, 8193]
        with pytest.raises(torch.OutOfMemoryError, match="dense scoring"):
            tables.reload("replacement", "v2")
        assert widths == [128, 8192]
        assert replacement.state is BackendState.CLOSED
        assert tables.version == version and tables.current is initial
        logits = initial.stage_projection.compute_logits(torch.ones(1, 2, dtype=torch.bfloat16), 0)
        metadata = ConstraintMetadata(torch.zeros(1, 3, dtype=torch.int32), torch.ones(1), 0, 4)
        assert initial.select_for_rows(logits, metadata, (0,)).valid_mask.all()

        fail_dense = False
        widths.clear()
        replacement = backend()
        assert tables.reload("replacement", "v2") is replacement
        assert widths == [128, 8192, 8193]
        assert replacement.stage_projection is not None
        assert replacement.stage_projection.vocab_size == 8320
        assert tables.version == "v2" and tables.current is replacement
        runner.synchronize.assert_called_once()
    finally:
        tables.close()


def _stage_logits(
    full: torch.Tensor, backend: AscendConstraintBackend, step: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pair backend input with global-ID logits for the independent CPU oracle."""
    vocab = backend.stage_vocab
    if vocab is None:
        return full, full
    projected = sorted({path[step] for root in _ROOTS for path in root})
    assert vocab.stage_token_ids[step].tolist() == projected
    # An accidentally included alignment column would dominate the normalizer.
    compact = torch.nn.functional.pad(
        full[:, projected], (0, vocab.vocab_size - len(projected)), value=1000
    )
    window = torch.full_like(full, -torch.inf)
    window[:, projected] = full[:, projected]
    return compact, window


@pytest.mark.parametrize("compact", [False, True])  # type: ignore[misc]
@pytest.mark.parametrize("step", [0, 1, 2])  # type: ignore[misc]
@pytest.mark.parametrize("broadcast_temperature", [False, True])  # type: ignore[misc]
@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_mixed_tries_match_shared_window_oracle_in_physical_row_order(
    compact: bool, step: int, broadcast_temperature: bool
) -> None:
    calls: list[int] = []

    def observed(*args: Any) -> tuple[torch.Tensor, torch.Tensor]:
        calls.append(args[0].shape[0])
        return _fused_candidate_set_op(*args)

    backend = AscendConstraintBackend(
        _table(),
        device=torch.device("cpu"),
        max_top_k=4,
        max_rows=16,
        op=observed,
    )
    full_bytes = backend.info.device_memory_bytes
    assert backend.stage_vocab is None
    backend.prepare_stage_vocab(compact)
    assert backend.state is BackendState.READY
    assert (backend.stage_vocab is not None) is compact
    assert (backend.info.device_memory_bytes > full_bytes) is compact
    assert backend._build_stage_vocab is None
    calls.clear()  # Exclude the startup readiness probe from routing assertions.
    roots = (1, 1, 0, 2, 2, 1)
    prefixes = torch.tensor(
        [[11, 7, 0], [237, 399, 0], [11, 7, 0], [11, 6, 0], [33, 21, 0], [555, 7, 0]],
        dtype=torch.int32,
    )
    temperatures = torch.tensor([2.0] if broadcast_temperature else [0.0, 2.0, 0.5, 1.0, 3.0, 1.0])
    full = torch.randn(6, 512, generator=torch.Generator().manual_seed(913)).bfloat16()
    logits, window = _stage_logits(full, backend, step)
    metadata = ConstraintMetadata(
        prefixes, temperatures, step, 4, torch.tensor(roots, dtype=torch.int32)
    )
    try:
        output = backend.select_for_rows(logits, metadata, roots)
        assert calls == [2, 1, 2, 1]
        request_output = backend.select_request(
            logits, SelectionRequest(prefixes, temperatures, step, 4, HostRoots(roots))
        )
        torch.testing.assert_close(output.token_ids, request_output.token_ids)
        torch.testing.assert_close(output.logprobs, request_output.logprobs)
        torch.testing.assert_close(output.valid_mask, request_output.valid_mask)
        checked = backend.select(logits, metadata)
        torch.testing.assert_close(output.token_ids, checked.token_ids)
        torch.testing.assert_close(output.logprobs, checked.logprobs)
        torch.testing.assert_close(output.valid_mask, checked.valid_mask)
        reference = SIDReference(_ROOTS, depth=3, vocab_size=512)
        expected = reference.select(
            window, temperatures, roots, [tuple(row[:step]) for row in prefixes.tolist()], 4
        )
        mask = expected.valid_mask
        torch.testing.assert_close(output.valid_mask, mask)
        torch.testing.assert_close(output.token_ids[mask], expected.token_ids[mask])
        torch.testing.assert_close(output.logprobs[mask], expected.logprobs[mask])
    finally:
        backend.close()
    assert backend.state is BackendState.CLOSED


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_host_routing_ignores_device_root_metadata() -> None:
    backend = AscendConstraintBackend(
        _table(),
        device=torch.device("cpu"),
        max_top_k=3,
        max_rows=2,
        op=_fused_candidate_set_op,
    )
    backend.prepare_stage_vocab(False)
    metadata = ConstraintMetadata(
        torch.tensor([[11, 7, 0]] * 2, dtype=torch.int32),
        torch.ones(2),
        2,
        3,
        cast(torch.Tensor, object()),
    )
    try:
        output = backend.select_for_rows(torch.zeros(2, 512), metadata, (0, 1))
        assert output.token_ids[0, output.valid_mask[0]].tolist() == [101, 211]
        assert output.token_ids[1, output.valid_mask[1]].tolist() == [0, 451]
    finally:
        backend.close()


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
@pytest.mark.parametrize("compact", [False, True])  # type: ignore[misc]
def test_low_mass_singleton_loses_to_confident_parent(compact: bool) -> None:
    backend = AscendConstraintBackend(
        _table(), device=torch.device("cpu"), max_top_k=2, max_rows=2, op=_fused_candidate_set_op
    )
    try:
        backend.prepare_stage_vocab(compact)
        # Both parents have equal cumulative scores. Only 221 is legal after
        # (53, 137), while (11, 7) permits both 101 and 211.
        logits = torch.full((2, 512), -20.0)
        logits[:, 101] = 8.0
        logits[0, 221] = 0.0
        logits[1, 211] = 7.0
        logits, _ = _stage_logits(logits, backend, 2)
        metadata = ConstraintMetadata(
            torch.tensor([[53, 137, 0], [11, 7, 0]], dtype=torch.int32), torch.zeros(1), 2, 2
        )
        output = backend.select_for_rows(logits, metadata, (0, 0))
        assert output.valid_mask.tolist() == [[True, False], [True, True]]
        assert output.token_ids[:, 0].tolist() == [221, 101]
        assert output.logprobs[0, 1] == INVALID_LOGIT
        assert output.logprobs[0, 0] < -7.99
        assert output.logprobs[1, 0] > -0.32
        assert output.logprobs[:, 0].argmax().item() == 1
        if not compact:
            _check_trie_parent_order(logits, metadata, output, compact)
    finally:
        backend.close()


def _check_trie_parent_order(
    logits: torch.Tensor, metadata: ConstraintMetadata, expected: ConstraintOutput, compact: bool
) -> None:
    from vllm_gr.constraints.layout.trie import TrieLayout

    layout = TrieLayout.from_paths(
        np.asarray(
            sorted((root, *path) for root, paths in enumerate(_ROOTS) for path in paths),
            dtype=np.int32,
        ),
        vocab_size=512,
        tokenizer_digest="sha256:" + "a" * 64,
        artifact_digest="sha256:" + "b" * 64,
    )
    backend = AscendConstraintBackend(layout, device=torch.device("cpu"), max_top_k=2, max_rows=2)
    try:
        backend.prepare_stage_vocab(compact)
        actual = backend.select_for_rows(logits, metadata, (0, 0))
        torch.testing.assert_close(actual.valid_mask, expected.valid_mask)
        torch.testing.assert_close(
            actual.token_ids[actual.valid_mask], expected.token_ids[expected.valid_mask]
        )
        torch.testing.assert_close(actual.logprobs, expected.logprobs)
        assert actual.logprobs[:, 0].argmax().item() == 1
    finally:
        backend.close()


def _near_tie_logits(temperature: float) -> torch.Tensor:
    full = torch.full((2, 512), -20.0)
    if temperature == 1.1:
        # The equal 1/4 gaps straddle a power of two after division.
        full[0, [221, 101]] = torch.tensor([35.25, 35.0])
        full[1, [101, 221, 211]] = torch.tensor([35.5, 35.25, 21.25])
    elif temperature == 0.03:
        # The top two logits in each row differ by exactly 1/16. Scaling
        # before centering rounds the two gaps in opposite directions.
        full[0, [221, 101]] = torch.tensor([1.0, 0.9375])
        full[1, [101, 221, 211]] = torch.tensor([16.0, 15.9375, 15.625])
    else:
        # Two tied maxima per row. Only parent 1 has extra mass on 211.
        full[0, [221, 101]] = 8.0
        full[1, [101, 221]] = 16.0
        full[1, 211] = 15.875
    return full


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
@pytest.mark.parametrize("compact", [False, True])  # type: ignore[misc]
@pytest.mark.parametrize("temperature", [0.0125, 0.03, 1.1])  # type: ignore[misc]
def test_temperature_preserves_parent_ranking(compact: bool, temperature: float) -> None:
    from vllm_gr.platforms.npu.beam_state import BeamState, advance_beams

    backend = AscendConstraintBackend(
        _table(), device=torch.device("cpu"), max_top_k=2, max_rows=2, op=_fused_candidate_set_op
    )
    try:
        backend.prepare_stage_vocab(compact)
        logits, window = _stage_logits(_near_tie_logits(temperature).bfloat16(), backend, 2)
        temperatures = torch.tensor([temperature])
        prefixes = torch.tensor([[53, 137, 0], [11, 7, 0]], dtype=torch.int32)
        metadata = ConstraintMetadata(prefixes, temperatures, 2, 2)
        output = backend.select_for_rows(logits, metadata, (0, 0))
        expected = SIDReference(_ROOTS, depth=3, vocab_size=512).select(
            window, temperatures, (0, 0), [(53, 137), (11, 7)], 2
        )
        assert output.token_ids[:, 0].tolist() == [221, 101]
        previous = BeamState(
            prefixes[None, :, :2].contiguous(),
            torch.zeros(1, 2),
            torch.tensor([[[0, 0], [0, 1]]]),
            torch.ones(1, 2, dtype=torch.bool),
        )
        state, parents = advance_beams(
            previous,
            output.token_ids,
            output.logprobs,
            output.valid_mask,
            batch_size=1,
            output_width=2,
        )
        assert state.sequences[0, :, -1].tolist() == [221, 101]
        assert parents[0].tolist() == [0, 1]
        assert output.logprobs[:, 0].argmax().item() == expected.logprobs[:, 0].argmax().item() == 0
        torch.testing.assert_close(output.logprobs[:, 0], expected.logprobs[:, 0])
    finally:
        backend.close()


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.npu_test  # type: ignore[misc]
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])  # type: ignore[misc]
@pytest.mark.parametrize("compact", [False, True])  # type: ignore[misc]
@pytest.mark.parametrize("temperature", [0.03, 1.1])  # type: ignore[misc]
def test_temperature_xllm_winner_matches_fp64(
    dtype: torch.dtype, compact: bool, temperature: float
) -> None:
    require_npu()
    from vllm_gr.platforms.npu.beam_state import BeamState
    from vllm_gr.platforms.npu.ops.xllm_beam import select_xllm_beams

    device = torch.device("npu:0")
    width = 128
    backend = AscendConstraintBackend(
        _table(), device=device, max_top_k=width, max_rows=width, dtype=dtype
    )
    try:
        backend.prepare_stage_vocab(compact)
        logits, window = _stage_logits(_near_tie_logits(temperature).to(dtype), backend, 2)
        temps = torch.tensor([temperature])
        reference = SIDReference(_ROOTS, depth=3, vocab_size=512).select(
            window, temps, (0, 0), [(53, 137), (11, 7)], width
        )
        order = reference.logprobs[:, 0].argsort(descending=True)
        assert order.tolist() == [0, 1]
        prefixes = torch.zeros((width, 3), dtype=torch.int32)
        prefixes[:2, :2] = torch.tensor([[53, 137], [11, 7]])
        prefixes = prefixes.to(device)
        output = backend.select_for_rows(
            torch.nn.functional.pad(logits, (0, 0, 0, width - 2)).to(device),
            ConstraintMetadata(prefixes, temps.to(device), 2, width),
            (0,) * width,
        )
        scores = torch.full((1, width), -torch.inf, device=device)
        scores[:, :2] = 0
        previous = BeamState(
            prefixes[None, :, :2].contiguous(), scores, None, torch.isfinite(scores)
        )
        decision = select_xllm_beams(
            previous,
            output.token_ids,
            output.logprobs,
            output.valid_mask,
            is_last=True,
            track_parents=False,
        )
        assert decision.parent_indices[0, :2].cpu().tolist() == order.tolist()
        assert decision.state.sequences[0, :2, -1].cpu().tolist() == [221, 101]
    finally:
        backend.close()


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.npu_test  # type: ignore[misc]
def test_compact_prefix_translation_with_invalid_global_ids() -> None:
    require_npu()
    from vllm_gr.platforms.npu.ops.catalog_scoring import local_prefixes

    prefixes = torch.tensor(
        [[0, 3, 99], [1, 0, 99], [-1, 4, 99], [2**31 - 1, -(2**31), 99]],
        dtype=torch.int32,
        device="npu:0",
    )
    first = torch.tensor([1, 127, 2, 0], dtype=torch.int32, device="npu:0")
    second = torch.tensor([2, 0, 127, 1], dtype=torch.int32, device="npu:0")
    expected = torch.tensor(
        [[1, 1, 0], [127, 2, 0], [127, 127, 0], [127, 127, 0]], dtype=torch.int32
    )
    for step in (2, 1):
        expected[:, step:] = 0
        actual = local_prefixes(prefixes, (first, second), 127, step)
        torch.testing.assert_close(actual.cpu(), expected)


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.npu_test  # type: ignore[misc]
@pytest.mark.parametrize("k", [1, 128])  # type: ignore[misc]
@pytest.mark.parametrize("temperature", [0.03, 1.1])  # type: ignore[misc]
def test_wide_window_includes_every_tile_and_excludes_padding(k: int, temperature: float) -> None:
    require_npu()
    from vllm_gr.platforms.npu.ops.catalog_scoring import score_wide_candidates

    width = 16387
    values = torch.full((8, width + 13), torch.nan)
    values[:, :width] = -20
    values[:2, :512] = _near_tie_logits(temperature)
    values[2, :width] = -torch.inf
    values[3, width - 1] = torch.inf
    values[4, width - 1] = torch.nan
    values[5, [0, width - 1]] = 1.0
    values[6, :width] = torch.linspace(-5.0, 5.0, width)
    values[7, [0, width - 1]] = torch.tensor([-3e38, 3e38])
    ids = torch.arange(k, dtype=torch.int32).repeat(8, 1)
    ids[:, 0] = torch.tensor([221, 101, 0, 0, 0, 0, width - 1, 0])
    mask = torch.ones_like(ids, dtype=torch.bool)
    if k > 1:
        mask[:, -1] = False
        ids[:, 1:3] = torch.tensor([-1, width])
    temps = torch.tensor([temperature, temperature, 0.0, 0.0, 1.0, 0.0, 2.0, 3e38])
    device = torch.device("npu:0")
    actual = score_wide_candidates(
        values.to(device)[:, :width], ids.to(device), mask.to(device), temps.to(device)
    ).cpu()
    expected = values[:, :width].double() / temps.masked_fill(temps == 0, 1)[:, None]
    expected = expected.log_softmax(1).gather(1, ids.long().clamp(0, width - 1)).float()
    expected[2] = -torch.inf
    expected.masked_fill_(~mask | (ids < 0) | (ids >= width), INVALID_LOGIT)
    torch.testing.assert_close(actual, expected, equal_nan=True, atol=2e-5, rtol=2e-5)
    assert actual[0, 0] > actual[1, 0]


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.npu_test  # type: ignore[misc]
@pytest.mark.parametrize("k", [7, 128, 256])  # type: ignore[misc]
def test_compact_scores_match_shared_window_on_npu(k: int) -> None:
    require_npu()
    from vllm_gr.constraints.scoring import score_selected_tokens
    from vllm_gr.platforms.npu.ops.catalog_scoring import score_compact_candidates

    device = torch.device("npu:0")
    # Non-power-of-two width and poisoned alignment padding. Only the first
    # slot is legal for the two low-temperature parents with tied maxima.
    width = 5259
    logits = torch.full((6, 5376), -20.0)
    logits[:, width:] = torch.nan
    logits[0, :2] = 8.0
    logits[1, :3] = torch.tensor([16.0, 16.0, 15.875])
    logits[2, :width] = -torch.inf
    logits[3, width - 1] = torch.inf
    logits[4, width - 1] = torch.nan
    logits[5, 0] = -torch.inf
    window = logits.to(device)[:, :width]
    temps = torch.tensor([0.0125, 0.0125, 0, 1, 0, 0.5], device=device)
    ids = torch.arange(k, dtype=torch.int32).repeat(6, 1)
    ids[:, 1:4] = torch.tensor([width - 1, -1, width], dtype=torch.int32)
    mask = torch.ones_like(ids, dtype=torch.bool)
    mask[:2, 1:] = False
    mask[:, -1] = False
    stage = torch.arange(width, dtype=torch.int64) * 2 + 11
    tokens, scores = score_compact_candidates(
        window, ids.to(device), mask.to(device), temps, stage.to(device)
    )
    expected = score_selected_tokens(window, ids.to(device), mask.to(device), temps)
    mapped = stage[ids.long().clamp(0, width - 1)].int()
    torch.testing.assert_close(tokens.cpu(), mapped.masked_fill(~mask, 0))
    actual = scores.cpu()
    torch.testing.assert_close(actual, expected.cpu(), atol=0, rtol=0, equal_nan=True)
    assert actual[0, 0] > actual[1, 0]
    assert torch.isneginf(actual[2, 0]) and torch.isneginf(actual[5, 0])
    assert torch.isnan(actual[3:5, 0]).all()
    assert (actual[:, 2:4] == INVALID_LOGIT).all()
    assert (actual[:, -1] == INVALID_LOGIT).all()


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.npu_test  # type: ignore[misc]
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])  # type: ignore[misc]
@pytest.mark.parametrize("k", [1, 4])  # type: ignore[misc]
@pytest.mark.parametrize("compact", [False, True])  # type: ignore[misc]
def test_real_constraint_backend_matches_shared_window_oracle(
    dtype: torch.dtype, k: int, compact: bool
) -> None:
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("No usable Ascend NPU")

    device = torch.device("npu:0")
    backend = AscendConstraintBackend(_table(), device=device, max_top_k=4, max_rows=2, dtype=dtype)
    prefixes = torch.tensor([[11, 7, 0], [11, 7, 0]], dtype=torch.int32)
    temperatures = torch.tensor([0.5, 1.0])
    row = torch.arange(512, dtype=torch.float32) / 64
    full = torch.stack((row, -row)).to(dtype)
    roots = (0, 1)
    reference = SIDReference(_ROOTS, depth=3, vocab_size=512)
    try:
        backend.prepare_stage_vocab(compact)
        assert (backend.stage_vocab is not None) is compact
        for step in range(3):
            logits, window = _stage_logits(full, backend, step)
            result = backend.select_for_rows(
                logits.to(device),
                ConstraintMetadata(
                    prefixes.to(device),
                    temperatures.to(device),
                    step,
                    k,
                    torch.tensor(roots, dtype=torch.int32, device=device),
                ),
                roots,
            )
            expected = reference.select(
                window, temperatures, roots, [tuple(row[:step]) for row in prefixes.tolist()], k
            )
            mask = expected.valid_mask
            torch.testing.assert_close(result.valid_mask.cpu(), mask)
            torch.testing.assert_close(result.token_ids.cpu()[mask], expected.token_ids[mask])
            torch.testing.assert_close(
                result.logprobs.cpu()[mask], expected.logprobs[mask], atol=2e-3, rtol=2e-3
            )
    finally:
        backend.close()


# ---------------------------------------------------------------------------
# Input validation contracts for the shared full-vocabulary selector.
# ---------------------------------------------------------------------------


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_unconstrained_rejects_non_2d_or_empty_logits() -> None:
    for logits in (
        torch.arange(6, dtype=torch.float32),
        torch.empty((0, 4), dtype=torch.float32),
        torch.empty((2, 0), dtype=torch.float32),
    ):
        with pytest.raises(ValueError, match=r"nonempty \[rows, vocab\] tensor"):
            select_unconstrained_candidates(logits, torch.ones(1), 4)


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_unconstrained_rejects_three_dimensional_logits() -> None:
    with pytest.raises(ValueError, match=r"nonempty \[rows, vocab\] tensor"):
        select_unconstrained_candidates(torch.zeros((1, 2, 3)), torch.ones(1), 2)


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_unconstrained_rejects_unsupported_logits_dtype() -> None:
    with pytest.raises(TypeError, match="float16, bfloat16, or float32"):
        select_unconstrained_candidates(torch.zeros((2, 8), dtype=torch.float64), torch.ones(2), 4)


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_unconstrained_rejects_non_positive_or_non_integer_top_k() -> None:
    logits = torch.zeros((2, 8), dtype=torch.float32)
    temperatures = torch.ones(2)
    for top_k in (0, -1, True, 2.5):
        # ``True`` is an ``int`` subclass and must not pass the exact-type check.
        with pytest.raises(ValueError, match="top_k must be positive"):
            select_unconstrained_candidates(logits, temperatures, top_k)


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_unconstrained_rejects_invalid_temperatures() -> None:
    logits = torch.zeros((2, 8), dtype=torch.float32)
    for temperatures in (
        torch.empty(2, dtype=torch.float64),
        torch.empty(2, dtype=torch.float32, device="meta"),
        torch.ones((2, 1)),
        torch.ones(3),
        torch.tensor(1.0),  # 0-D scalars: the contract requires exactly 1-D.
    ):
        with pytest.raises(
            ValueError, match="temperatures must be one or one per row on logits.device"
        ):
            select_unconstrained_candidates(logits, temperatures, 4)


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_unconstrained_accepts_broadcast_temperatures() -> None:
    logits = torch.tensor([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]])
    for temperatures in (torch.tensor([1.0]), torch.tensor([2.0])):
        result = select_unconstrained_candidates(logits, temperatures, 2)
        assert result.valid_mask.all()
        assert result.token_ids.tolist() == [[2, 1], [2, 1]]
        expected = (logits / temperatures).log_softmax(dim=-1)[:, [2, 1]]
        torch.testing.assert_close(result.logprobs, expected)


# ---------------------------------------------------------------------------
# Constrained Top-K wrapper: dispatch contract through a stubbed operator.
# ---------------------------------------------------------------------------


def _stub_ops(op: Any) -> ModuleType:
    stub = ModuleType("custom_ops_lib")
    # setattr keeps mypy strict happy: ModuleType has no static attributes.
    setattr(stub, "rec_constrained_topk", op)
    return stub


def _wrapper_args(step: int, offsets1: Any, offsets2: Any) -> dict[str, Any]:
    return {
        "logits": torch.zeros((2, 8), dtype=torch.float32),
        "sequence_group": torch.zeros(2, dtype=torch.int64),
        "first_token_ids": torch.zeros(2, dtype=torch.int64),
        "prefix1_offsets": offsets1,
        "prefix1_values": torch.zeros(4, dtype=torch.int64),
        "prefix1_pair_keys": torch.zeros(4, dtype=torch.int64),
        "prefix2_value_offsets": offsets2,
        "prefix2_values": torch.zeros(4, dtype=torch.int64),
        "temperatures": torch.zeros(2, dtype=torch.float32),
        "current_step": step,
        "top_k": 4,
    }


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_wrapper_raises_runtime_error_without_custom_ops(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_rec_topk, "_custom_ops", lambda: None)
    args = _wrapper_args(1, torch.tensor([0, 2]), torch.tensor([0]))
    with pytest.raises(
        RuntimeError, match=r"custom_ops_lib cannot be imported.*use the Torch implementation"
    ):
        rec_constrained_topk_npu(**args)


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_wrapper_raises_when_operator_is_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_rec_topk, "_custom_ops", lambda: ModuleType("custom_ops_lib"))
    args = _wrapper_args(1, torch.tensor([0, 2]), torch.tensor([0]))
    with pytest.raises(RuntimeError, match="does not export rec_constrained_topk"):
        rec_constrained_topk_npu(**args)


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_unavailable_reason_describes_each_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_rec_topk, "_custom_ops", lambda: None)
    assert _rec_topk.unavailable_reason() == "custom_ops_lib cannot be imported"
    monkeypatch.setattr(_rec_topk, "_custom_ops", lambda: ModuleType("custom_ops_lib"))
    assert _rec_topk.unavailable_reason() == "custom_ops_lib does not export rec_constrained_topk"
    monkeypatch.setattr(_rec_topk, "_custom_ops", lambda: _stub_ops(Mock()))
    assert _rec_topk.unavailable_reason() == ""


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_is_available_reflects_the_stubbed_operator(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_rec_topk, "_custom_ops", lambda: None)
    assert _rec_topk.is_available() is False
    monkeypatch.setattr(_rec_topk, "_custom_ops", lambda: _stub_ops(Mock()))
    assert _rec_topk.is_available() is True


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_resolve_returns_the_operator_when_available(monkeypatch: pytest.MonkeyPatch) -> None:
    operation = Mock()
    monkeypatch.setattr(_rec_topk, "_custom_ops", lambda: _stub_ops(operation))
    assert _rec_topk.resolve_rec_constrained_topk_npu() is operation


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_resolve_rejects_missing_or_non_callable_operator(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_rec_topk, "_custom_ops", lambda: None)
    with pytest.raises(RuntimeError, match="cannot be imported"):
        _rec_topk.resolve_rec_constrained_topk_npu()
    monkeypatch.setattr(_rec_topk, "_custom_ops", lambda: ModuleType("custom_ops_lib"))
    with pytest.raises(RuntimeError, match="does not export rec_constrained_topk"):
        _rec_topk.resolve_rec_constrained_topk_npu()
    monkeypatch.setattr(_rec_topk, "_custom_ops", lambda: _stub_ops(object()))
    with pytest.raises(RuntimeError, match="does not export rec_constrained_topk"):
        _rec_topk.resolve_rec_constrained_topk_npu()


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_wrapper_resolves_step_one_degree_from_offsets(monkeypatch: pytest.MonkeyPatch) -> None:
    operation = Mock(return_value=(torch.zeros(2, 4), torch.zeros(2, 4)))
    monkeypatch.setattr(_rec_topk, "_custom_ops", lambda: _stub_ops(operation))
    args = _wrapper_args(1, torch.tensor([0, 2, 5]), torch.tensor([0]))
    rec_constrained_topk_npu(**args)
    # Bound 0 means auto: the wrapper resolves and dispatches the maximum.
    assert operation.call_args.args[11] == 3


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_wrapper_rejects_undersized_or_negative_degree_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    operation = Mock()
    monkeypatch.setattr(_rec_topk, "_custom_ops", lambda: _stub_ops(operation))
    for bound in (2, -1):
        args = _wrapper_args(1, torch.tensor([0, 2, 5]), torch.tensor([0]))
        args["max_prefix1_degree"] = bound
        with pytest.raises(ValueError, match="max_prefix1_degree"):
            rec_constrained_topk_npu(**args)
    assert operation.call_count == 0


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_resolve_degree_bound_covers_singleton_and_boundary_offsets() -> None:
    resolve = _rec_topk._resolve_degree_bound
    # Singleton/empty offsets derive no degrees; any explicit bound passes.
    assert resolve(torch.zeros(1), 0, "bound") == 0
    assert resolve(torch.zeros(0), 5, "bound") == 5
    with pytest.raises(ValueError, match=r"must be 0 \(auto\) or at least 3"):
        resolve(torch.tensor([0, 2, 5]), 2, "bound")
    # An explicit bound equal to the actual maximum is kept as-is.
    assert resolve(torch.tensor([0, 2, 5]), 3, "bound") == 3


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_wrapper_resolves_step_two_degree_from_value_offsets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    operation = Mock(return_value=(torch.zeros(2, 4), torch.zeros(2, 4)))
    monkeypatch.setattr(_rec_topk, "_custom_ops", lambda: _stub_ops(operation))
    offsets1 = torch.tensor([0, 7, 9])  # degrees 7 and 2; step 2 must not use these.
    args = _wrapper_args(2, offsets1, torch.tensor([0, 4]))
    # Bound above the actual maximum (7): if step 2 wrongly recomputed it from
    # offsets it would become 7, so asserting 9 proves the caller's bound survives.
    args["max_prefix1_degree"] = 9
    args["max_prefix2_degree"] = 0
    rec_constrained_topk_npu(**args)
    dispatched = operation.call_args.args
    assert dispatched[11] == 9  # prefix1 bound is not reset to the derived maximum.
    assert dispatched[12] == 4  # prefix2 auto-resolves to its own maximum.


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_wrapper_keeps_explicit_sufficient_degree_bound(monkeypatch: pytest.MonkeyPatch) -> None:
    operation = Mock(return_value=(torch.zeros(2, 4), torch.zeros(2, 4)))
    monkeypatch.setattr(_rec_topk, "_custom_ops", lambda: _stub_ops(operation))
    args = _wrapper_args(1, torch.tensor([0, 2, 5]), torch.tensor([0]))
    args["max_prefix1_degree"] = 9
    rec_constrained_topk_npu(**args)
    assert operation.call_args.args[11] == 9


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_wrapper_skips_degree_resolution_on_other_steps(monkeypatch: pytest.MonkeyPatch) -> None:
    operation = Mock(return_value=(torch.zeros(2, 4), torch.zeros(2, 4)))
    monkeypatch.setattr(_rec_topk, "_custom_ops", lambda: _stub_ops(operation))
    offsets = torch.tensor([0, 2, 5])
    for step in (0, 3):
        args = _wrapper_args(step, offsets, offsets)
        rec_constrained_topk_npu(**args)
        # Steps outside 1/2 own their degree bounds upstream; none are resolved.
        assert operation.call_args.args[11] == 0
        assert operation.call_args.args[12] == 0


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_wrapper_widens_bfloat16_logits_to_float32(monkeypatch: pytest.MonkeyPatch) -> None:
    operation = Mock(return_value=(torch.zeros(2, 4), torch.zeros(2, 4)))
    monkeypatch.setattr(_rec_topk, "_custom_ops", lambda: _stub_ops(operation))
    args = _wrapper_args(1, torch.tensor([0]), torch.tensor([0]))
    args["logits"] = torch.zeros((2, 8), dtype=torch.bfloat16)
    rec_constrained_topk_npu(**args)
    assert operation.call_args.args[0].dtype == torch.float32
    # The wrapper must not mutate the caller's tensor.
    assert args["logits"].dtype == torch.bfloat16


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_wrapper_forwards_float16_logits_without_casting(monkeypatch: pytest.MonkeyPatch) -> None:
    operation = Mock(return_value=(torch.zeros(2, 4), torch.zeros(2, 4)))
    monkeypatch.setattr(_rec_topk, "_custom_ops", lambda: _stub_ops(operation))
    args = _wrapper_args(1, torch.tensor([0]), torch.tensor([0]))
    args["logits"] = torch.zeros((2, 8), dtype=torch.float16)
    rec_constrained_topk_npu(**args)
    assert operation.call_args.args[0].dtype == torch.float16
    assert args["logits"].dtype == torch.float16


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_wrapper_forwards_the_shared_operator_signature(monkeypatch: pytest.MonkeyPatch) -> None:
    operation = Mock(return_value=(torch.zeros(2, 4), torch.zeros(2, 4)))
    monkeypatch.setattr(_rec_topk, "_custom_ops", lambda: _stub_ops(operation))
    args = _wrapper_args(1, torch.tensor([0]), torch.tensor([0]))
    rec_constrained_topk_npu(**args)
    dispatched = operation.call_args.args
    assert len(dispatched) == 13
    for index, name in enumerate(
        (
            "logits",
            "sequence_group",
            "first_token_ids",
            "prefix1_offsets",
            "prefix1_values",
            "prefix1_pair_keys",
            "prefix2_value_offsets",
            "prefix2_values",
            "temperatures",
        )
    ):
        assert dispatched[index] is args[name], name
    assert dispatched[9] == 1  # current_step
    assert dispatched[10] == 4  # top_k
