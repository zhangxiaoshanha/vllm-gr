# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Full-head selection for four-level SID catalogs after the model forward."""

from __future__ import annotations

from dataclasses import replace

import torch

from vllm_gr.config.models import MAX_CONSTRAINT_CANDIDATE_WIDTH, ConstraintBackendKind
from vllm_gr.constraints.backend import (
    BackendState,
    Capabilities,
    ConstraintBackendInfo,
    ConstraintMetadata,
    ConstraintOutput,
    HostRoots,
    SelectionRequest,
    SelectionResult,
    metadata_from_request,
    result_from_output,
    validate_select_inputs,
)
from vllm_gr.constraints.sid4 import SID4Table

from .candidates import select_unconstrained_candidates


class AscendSID4Backend:
    """Reconstruct each path from the Beam history after parent gathering."""

    stage_vocab: None = None
    stage_projection: None = None

    def __init__(
        self,
        table: SID4Table,
        *,
        device: torch.device,
        dtype: torch.dtype,
        max_rows: int,
        max_top_k: int,
    ) -> None:
        if not 1 <= max_top_k <= MAX_CONSTRAINT_CANDIDATE_WIDTH or max_rows < 1:
            raise ValueError("unsupported SID4 capacity")
        self.state = BackendState.INITIALIZING
        self._levels = [
            (
                torch.from_numpy(level.offsets).to(device),
                torch.from_numpy(level.tokens).to(device),
                torch.arange(level.max_degree, dtype=torch.int32, device=device),
            )
            for level in table.levels
        ]
        self.info = ConstraintBackendInfo(
            table_metadata=table.metadata,
            backend=ConstraintBackendKind.PLATFORM,
            max_top_k=max_top_k,
            max_rows=max_rows,
            host_memory_bytes=0,
            device_memory_bytes=sum(
                t.numel() * t.element_size() for level in self._levels for t in level
            ),
            capabilities=Capabilities(fixed_output=True, host_routing=True),
        )
        # Keep intermediate padded rows bounded even for a wide root.
        self._chunk = max(1, (1 << 20) // max(level.max_degree for level in table.levels))
        try:
            # Follow the lexicographically first path with tied logits. This
            # exercises all four lookups before publication, including reloads.
            logits = torch.zeros((1, table.metadata.vocab_size), dtype=dtype, device=device)
            temps = torch.ones(1, dtype=torch.float32, device=device)
            prefix = torch.zeros((1, 3), dtype=torch.int32, device=device)
            roots = torch.zeros(1, dtype=torch.int32, device=device)
            for step, level in enumerate(table.levels):
                result = self._select(logits, ConstraintMetadata(prefix, temps, step, 1), roots)
                if not result.valid_mask.item() or result.token_ids.item() != int(level.tokens[0]):
                    raise RuntimeError(f"SID4 readiness failed at step {step}")
                if step < 3:
                    prefix[:, step].copy_(result.token_ids[:, 0])
        except BaseException:
            self.close()
            raise
        self.state = BackendState.READY

    def prepare_stage_vocab(self, enabled: bool) -> None:
        if enabled:
            raise ValueError("SID4 requires the full LM head")

    def close(self) -> None:
        self._levels.clear()
        self.state = BackendState.CLOSED

    def _select(
        self, logits: torch.Tensor, metadata: ConstraintMetadata, nodes: torch.Tensor
    ) -> ConstraintOutput:
        """Use CSR edge ordinals as next-level node IDs, without device readback."""
        live = torch.ones_like(nodes, dtype=torch.bool)
        for step in range(metadata.current_step + 1):
            offsets, tokens, columns = self._levels[step]
            begin = offsets.index_select(0, nodes)
            end = offsets.index_select(0, nodes + 1)
            indices = begin[:, None] + columns
            valid = live[:, None] & (indices < end[:, None])
            indices = indices.masked_fill(~valid, 0)
            ids = tokens.index_select(0, indices.flatten()).view_as(indices)
            if step == metadata.current_step:
                break
            matches = valid & (ids == metadata.prefix_token_ids[:, step, None])
            live = matches.any(dim=1)
            nodes = indices.masked_fill(~matches, 0).amax(dim=1)
        # Sorted children preserve the global token tie order. Mask padding
        # before the shared selector computes the complete legal normalizer.
        values = logits.gather(1, ids.long()).masked_fill(~valid, -torch.inf)
        selected = select_unconstrained_candidates(values, metadata.temperatures, metadata.top_k)
        indices = selected.token_ids.masked_fill(~selected.valid_mask, 0).long()
        global_ids = ids.gather(1, indices).masked_fill(~selected.valid_mask, 0)
        return ConstraintOutput(global_ids, selected.logprobs, selected.valid_mask)

    def _run(
        self, logits: torch.Tensor, meta: ConstraintMetadata, roots: torch.Tensor
    ) -> ConstraintOutput:
        if self.state is not BackendState.READY:
            raise RuntimeError("SID4 backend is not ready or is closed")
        if logits.device != self._levels[0][0].device:
            raise ValueError("SID4 logits and tables must be on the same device")
        if logits.shape[0] <= self._chunk:
            return self._select(logits, meta, roots)
        outputs = []
        for start in range(0, logits.shape[0], self._chunk):
            rows = slice(start, start + self._chunk)
            temps = meta.temperatures if meta.temperatures.numel() == 1 else meta.temperatures[rows]
            part = ConstraintMetadata(
                meta.prefix_token_ids[rows], temps, meta.current_step, meta.top_k
            )
            outputs.append(self._select(logits[rows], part, roots[rows]))
        return ConstraintOutput(
            torch.cat([o.token_ids for o in outputs]),
            torch.cat([o.logprobs for o in outputs]),
            torch.cat([o.valid_mask for o in outputs]),
        )

    def select_for_rows(
        self, logits: torch.Tensor, metadata: ConstraintMetadata, trie_ids: tuple[int, ...]
    ) -> ConstraintOutput:
        if (
            not isinstance(trie_ids, tuple)
            or len(trie_ids) != logits.shape[0]
            or any(
                type(root) is not int or not 0 <= root < self.info.table_metadata.trie_count
                for root in trie_ids
            )
        ):
            raise ValueError("expected one valid SID4 trie_id per logits row")
        # Host routing is already checked. Avoid the checked device-root synchronization.
        info = replace(self.info, table_metadata=replace(self.info.table_metadata, trie_count=1))
        validate_select_inputs(logits, replace(metadata, trie_ids=None), info, max_step=3)
        roots = torch.tensor(trie_ids, dtype=torch.int32, device=logits.device)
        return self._run(logits, metadata, roots)

    def select(self, logits: torch.Tensor, metadata: ConstraintMetadata) -> ConstraintOutput:
        validate_select_inputs(logits, metadata, self.info, max_step=3)
        roots = metadata.trie_ids
        if roots is None:
            roots = torch.zeros(logits.shape[0], dtype=torch.int32, device=logits.device)
        return self._run(logits, metadata, roots)

    def select_request(self, logits: torch.Tensor, request: SelectionRequest) -> SelectionResult:
        if isinstance(request.routing, HostRoots):
            meta = ConstraintMetadata(
                request.prefixes, request.temperatures, request.step, request.top_k
            )
            return result_from_output(self.select_for_rows(logits, meta, request.routing.roots))
        return result_from_output(self.select(logits, metadata_from_request(request)))
