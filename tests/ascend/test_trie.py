# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Compare the fixed-depth Ascend selector to a full-prefix host reference."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tests.ascend.sid_reference import SIDReference
from vllm_gr.config import GRConfig
from vllm_gr.config.models import (
    TRIE_TABLE_FORMAT,
    ConstraintBackendKind,
    ConstraintTableSpec,
)
from vllm_gr.config.parser import gr_config_from_mapping
from vllm_gr.constraints.artifact import build_trie_artifact, load_trie_artifact
from vllm_gr.constraints.backend import ConstraintMetadata, HostRoots, SelectionRequest
from vllm_gr.constraints.scoring import INVALID_LOGIT
from vllm_gr.platforms.npu.beam_state import BeamState, advance_beams
from vllm_gr.platforms.npu.candidates import AscendConstraintBackend

_DIGEST = "sha256:" + "b" * 64
_CATALOGS = [
    [(1, 3, 4, 0), (1, 3, 4, 7), (1, 3, 4, 8), (1, 3, 6, 9), (2, 3, 4, 10)],
    [(1, 3, 4, 11), (1, 3, 4, 12), (1, 3, 6, 8), (2, 3, 4, 7)],
]


def _catalogs(depth: int) -> list[list[tuple[int, ...]]]:
    # A shared penultimate token must not erase the earlier branch.
    return [
        [(*p, *([3] * (depth - 5)), p[3]) if depth > 4 else p for p in row] for row in _CATALOGS
    ]


def _spec(tmp_path: Path, depth: int = 4) -> ConstraintTableSpec:
    data = build_trie_artifact(_catalogs(depth), vocab_size=16, tokenizer_digest=_DIGEST)
    path = tmp_path / "trie.safetensors"
    path.write_bytes(data)
    return ConstraintTableSpec(
        path=str(path),
        enabled=True,
        format=TRIE_TABLE_FORMAT,
        max_top_k=4,
        backend=ConstraintBackendKind.PLATFORM,
        tokenizer_digest=_DIGEST,
        artifact_digest="sha256:" + hashlib.sha256(data).hexdigest(),
    )


@pytest.mark.cpu_test  # type: ignore[misc]
@pytest.mark.l1  # type: ignore[misc]
def test_trie_config_and_artifact_guards(tmp_path: Path) -> None:
    spec = _spec(tmp_path)
    doc = {
        "gr": {
            "constraint_mode": "table",
            "constraint_table": {
                "format": spec.format,
                "path": spec.path,
                "backend": "platform",
                "max_top_k": 4,
                "digests": {"artifact": spec.artifact_digest, "tokenizer": _DIGEST},
            },
            "beam_width": [4] * 4,
            "candidate_width": [4] * 4,
            "max_decode_steps": 4,
        }
    }
    gr = gr_config_from_mapping(doc)
    config = SimpleNamespace(additional_config={})
    gr.write_to_vllm_config(config)
    assert GRConfig.from_vllm_config(config).constraint_config.table == spec
    assert gr.constraint_depth == 4
    assert replace(gr, beam_max_decode_steps=6).constraint_depth == 4
    with pytest.raises(ValueError, match="depth"):
        build_trie_artifact(
            [[(1, 2, 3, 4), (1, 2, 3, 4, 5)]], vocab_size=16, tokenizer_digest=_DIGEST
        )
    with pytest.raises(ValueError, match="fixed Beam"):
        gr_config_from_mapping(
            {"gr": {**doc["gr"], "beam_width": [4] * 2, "candidate_width": [4] * 2}}
        )
    with pytest.raises(ValueError, match="native Ascend"):
        replace(spec, backend=ConstraintBackendKind.CUDA)
    with pytest.raises(ValueError, match="digest"):
        load_trie_artifact(replace(spec, artifact_digest=_DIGEST), 16)
    with pytest.raises(ValueError, match="tokenizer"):
        load_trie_artifact(replace(spec, tokenizer_digest="sha256:" + "c" * 64), 16)
    with pytest.raises(ValueError, match="vocabulary"):
        load_trie_artifact(spec, 15)
    for path in [(1, 2), (1, 2, 3, 4, 5, 6, 7), (1, 2, 3, 16), (1, 2, 3, -1)]:
        with pytest.raises(ValueError, match="depth"):
            build_trie_artifact([[path]], vocab_size=16, tokenizer_digest=_DIGEST)


@pytest.mark.cpu_test  # type: ignore[misc]
@pytest.mark.l1  # type: ignore[misc]
def test_trie_rejects_noncanonical_rows(tmp_path: Path) -> None:
    import numpy as np
    from safetensors.numpy import save

    spec = _spec(tmp_path)
    assert spec.path is not None
    rows = [
        ([[0, 1, 2, 3, 4], [2, 1, 2, 3, 5]], "contiguous"),
        ([[0, 1, 2, 3, 4], [0, 1, 2, 3, 4]], "duplicate"),
        ([[0, 1, 2, 3, 4], [0, 1, 2, 3, 2]], "sorted"),
        ([[0, 1, 2, 3, 16]], "vocabulary"),
    ]
    for paths, error in rows:
        data = save(
            {"paths": np.array(paths, dtype=np.int32)},
            metadata={
                "format": TRIE_TABLE_FORMAT,
                "depth": "4",
                "vocab_size": "16",
                "tokenizer_digest": _DIGEST,
            },
        )
        Path(spec.path).write_bytes(data)
        digest = "sha256:" + hashlib.sha256(data).hexdigest()
        with pytest.raises(ValueError, match=error):
            load_trie_artifact(replace(spec, artifact_digest=digest), 16)


@pytest.mark.cpu_test  # type: ignore[misc]
@pytest.mark.l1  # type: ignore[misc]
def test_trie_rejects_noninteger_tensor_header(tmp_path: Path) -> None:
    import json

    spec = _spec(tmp_path)
    assert spec.path is not None
    path = Path(spec.path)
    data = path.read_bytes()
    offset = 8 + int.from_bytes(data[:8], "little")
    for field, index, value in (("shape", 1, 5.0), ("data_offsets", 0, False)):
        header = json.loads(data[8:offset])
        header["paths"][field][index] = value
        encoded = json.dumps(header).encode()
        malformed = len(encoded).to_bytes(8, "little") + encoded + data[offset:]
        path.write_bytes(malformed)
        digest = "sha256:" + hashlib.sha256(malformed).hexdigest()
        with pytest.raises(ValueError, match="paths tensor"):
            load_trie_artifact(replace(spec, artifact_digest=digest), 16)


@pytest.mark.cpu_test  # type: ignore[misc]
@pytest.mark.l1  # type: ignore[misc]
def test_trie_dead_prefix_zero_token_and_tied_cutoff(tmp_path: Path) -> None:
    table = load_trie_artifact(_spec(tmp_path), 16)
    backend = AscendConstraintBackend(
        table, device=torch.device("cpu"), dtype=torch.float32, max_rows=4, max_top_k=4
    )
    prefixes = torch.tensor(
        [[1, 3, 4, 0], [1, 3, 4, 0], [7, 3, 4, 0], [1, 3, 5, 0]], dtype=torch.int32
    )
    temps = torch.tensor([0.0, 2.0, 1.0, 0.5])
    logits = torch.zeros(4, 16)
    logits[:, 15] = 100.0
    logits[1, 12] = 2.0
    roots = (0, 1, 0, 1)
    result = backend.select_request(
        logits, SelectionRequest(prefixes, temps, 3, 2, HostRoots(roots))
    )
    assert backend.info.capabilities.host_routing
    assert not backend.info.capabilities.fixed_output
    assert result.token_ids.tolist() == [[0, 7], [12, 11], [0, 0], [0, 0]]
    assert result.valid_mask.tolist() == [[True, True]] * 2 + [[False, False]] * 2
    torch.testing.assert_close(result.logprobs[0], torch.zeros(3).log_softmax(0)[:2])
    torch.testing.assert_close(result.logprobs[1], torch.tensor([1.0, 0.0]).log_softmax(0))
    assert (result.logprobs[2:] == INVALID_LOGIT).all()
    meta = ConstraintMetadata(prefixes, temps, 3, 2, torch.tensor(roots, dtype=torch.int32))
    torch.testing.assert_close(backend.select(logits, meta).logprobs, result.logprobs)
    with pytest.raises(ValueError, match="trie_id"):
        backend.select_for_rows(logits, meta, (0, 1, 2, 0))
    with pytest.raises(ValueError, match="current_step"):
        backend.select(logits, replace(meta, current_step=4))
    backend.close()
    with pytest.raises(RuntimeError, match="closed"):
        backend.select(logits, meta)


@pytest.mark.parametrize("batch", [1, 4])  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    "target",
    [
        pytest.param("cpu", marks=[pytest.mark.l1, pytest.mark.cpu_test]),
        pytest.param("npu:0", marks=[pytest.mark.l2, pytest.mark.npu_test]),
    ],
)
@pytest.mark.parametrize("depth", [4, 5, 6])  # type: ignore[misc]
def test_trie_candidates_and_survivors(tmp_path: Path, batch: int, target: str, depth: int) -> None:
    if target != "cpu":
        pytest.importorskip("torch_npu")
        if not torch.npu.is_available():
            pytest.skip("No usable Ascend NPU")
    device = torch.device(target)
    table = load_trie_artifact(_spec(tmp_path, depth), 16)
    backend = AscendConstraintBackend(
        table, device=device, dtype=torch.float16, max_rows=batch * 4, max_top_k=4
    )
    workspace = None
    if device.type == "npu":
        from vllm_gr.platforms.npu.ops.beam_kernel import BeamAdvanceWorkspace

        workspace = BeamAdvanceWorkspace(batch, 4, 4, depth, device)
    reference = SIDReference(_catalogs(depth), depth=depth, vocab_size=16)
    state: BeamState | None = None
    oracle: BeamState | None = None
    generator = torch.Generator().manual_seed(619)
    for step in range(depth):
        width = 1 if step == 0 else 4
        rows = batch * width
        roots = tuple(b % 2 for b in range(batch) for _ in range(width))
        prefixes = torch.zeros((rows, depth), dtype=torch.int32, device=device)
        if state is not None:
            prefixes[:, :step].copy_(state.sequences.reshape(rows, step))
        logits = torch.randn((rows, 16), generator=generator).half()
        temps = torch.tensor([0.0, 0.5, 1.0, 2.0] * rows)[:rows]
        meta = ConstraintMetadata(prefixes, temps.to(device), step, 4)
        actual = backend.select_for_rows(logits.to(device), meta, roots)
        host_prefixes: list[tuple[int, ...]] = (
            [()] * rows
            if oracle is None
            else [tuple(row) for row in oracle.sequences.reshape(rows, step).tolist()]
        )
        expected = reference.select(logits, temps, roots, host_prefixes, 4)
        torch.testing.assert_close(actual.valid_mask.cpu(), expected.valid_mask)
        torch.testing.assert_close(actual.token_ids.cpu(), expected.token_ids)
        torch.testing.assert_close(
            actual.logprobs.cpu(),
            expected.logprobs.masked_fill(~expected.valid_mask, INVALID_LOGIT),
            atol=1e-5,
            rtol=1e-5,
        )
        state, parents = advance_beams(
            state,
            actual.token_ids,
            actual.logprobs,
            actual.valid_mask,
            batch_size=batch,
            output_width=4,
            workspace=workspace,
        )
        oracle, expected_parents = advance_beams(
            oracle,
            expected.token_ids,
            expected.logprobs,
            expected.valid_mask,
            batch_size=batch,
            output_width=4,
        )
        torch.testing.assert_close(parents.cpu(), expected_parents)
        torch.testing.assert_close(state.sequences.cpu(), oracle.sequences)
        torch.testing.assert_close(state.scores.cpu(), oracle.scores, atol=1e-5, rtol=1e-5)
    backend.close()


@pytest.mark.cpu_test  # type: ignore[misc]
@pytest.mark.l1  # type: ignore[misc]
def test_trie_readiness_checks_every_root_and_closes_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    table = load_trie_artifact(_spec(tmp_path, 6), 16)
    original = AscendConstraintBackend.select_for_readiness
    visits: list[tuple[int, int]] = []
    failed: list[AscendConstraintBackend] = []

    def check(
        self: AscendConstraintBackend, logits: torch.Tensor, metadata: ConstraintMetadata
    ) -> object:
        assert metadata.trie_ids is not None
        key = (int(metadata.trie_ids[0]), metadata.current_step)
        visits.append(key)
        out = original(self, logits, metadata)
        if key == (1, 5):
            failed.append(self)
            out.logprobs[~out.valid_mask] = -torch.inf
        return out

    monkeypatch.setattr(AscendConstraintBackend, "select_for_readiness", check)
    with pytest.raises(RuntimeError, match="padding"):
        AscendConstraintBackend(table, device=torch.device("cpu"), max_rows=4, max_top_k=4)
    assert visits == [(root, step) for root in range(2) for step in range(6)]
    assert failed[0].state.name == "CLOSED"
