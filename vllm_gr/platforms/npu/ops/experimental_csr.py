# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Experimental root-local CSR selection with beam-carried edge IDs."""

import torch
import triton
import triton.language as tl

from vllm_gr.platforms.npu.candidates import _score_catalog


@triton.jit
def _rank_rows(
    X,
    NODES,
    OFF,
    TOK,
    MAP,
    IDS,
    EDGES,
    STRIDE: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    COMPACT: tl.constexpr,
):
    row = tl.program_id(0)
    node = tl.load(NODES + row)
    safe = tl.maximum(node, 0)
    lo = tl.load(OFF + safe)
    hi = tl.where(node >= 0, tl.load(OFF + safe + 1), lo)
    # Select lexicographically by descending score and ascending edge index.
    # Re-scan only the live CSR segment. This prototype targets small K.
    prev_score = float("inf")
    prev_edge = -1
    for rank in tl.static_range(K):
        best = -float("inf")
        edge = 2147483647
        for start in range(lo, hi, BLOCK):
            ix = start + tl.arange(0, BLOCK)
            mask = ix < hi
            token = tl.load(TOK + ix, mask, 0)
            if COMPACT:
                token = tl.load(MAP + token, mask, 0)
            val = tl.load(X + row * STRIDE + token, mask, -float("inf")).to(tl.float32)
            eligible = (val < prev_score) | ((val == prev_score) & (ix > prev_edge))
            val = tl.where(eligible & (tl.abs(val) < float("inf")), val, -float("inf"))
            peak = tl.max(val, 0)
            first = tl.min(tl.where(val == peak, ix, 2147483647), 0)
            edge = tl.where(peak > best, first, edge)
            best = tl.maximum(peak, best)
        ok = best > -float("inf")
        col = tl.load(TOK + tl.where(ok, edge, 0))
        if COMPACT:
            col = tl.load(MAP + col)
        tl.store(IDS + row * K + rank, tl.where(ok, col, 0))
        tl.store(EDGES + row * K + rank, tl.where(ok, edge, -1))
        prev_score = best
        prev_edge = edge


def _rank_wide(logits, nodes, level, projection, step, k):
    # Native sort avoids K scans of each segment when K is large. Only the
    # current layer is padded; prefix layers use the carried CSR addresses.
    offsets, tokens, columns = level
    active = nodes >= 0
    nodes = nodes.clamp_min(0)
    pos = offsets.index_select(0, nodes)[:, None] + columns
    legal = active[:, None] & (pos < offsets.index_select(0, nodes + 1)[:, None])
    pos = pos.masked_fill(~legal, 0)
    ids = tokens.index_select(0, pos.flatten()).view_as(pos)
    if projection is not None:
        ids = projection.token_to_column[step].index_select(0, ids.flatten()).view_as(pos)
    scores = logits.gather(1, ids.long()).float()
    scores.masked_fill_(~legal | ~torch.isfinite(scores), -torch.inf)
    ranked, order = scores.sort(dim=1, descending=True, stable=True)
    order = order[:, :k]
    valid = torch.isfinite(ranked[:, :k])
    selected = ids.gather(1, order).masked_fill(~valid, 0)
    edges = pos.gather(1, order).masked_fill(~valid, -1)
    if k > columns.numel():
        pad = (0, k - columns.numel())
        selected = torch.nn.functional.pad(selected, pad)
        edges = torch.nn.functional.pad(edges, pad, value=-1)
    return selected, edges


def select(logits, nodes, levels, meta, projection=None):
    """Return scores and root-local edge addresses for the next parent gather."""
    rows, _width = logits.shape
    k, step = meta.top_k, meta.current_step
    if not (0 < k <= 256 and logits.stride(1) == 1 and rows * logits.stride(0) < 2**31):
        raise ValueError("CSR prototype requires K <= 256 and contiguous vocabulary rows")
    if nodes.shape != (rows,) or nodes.dtype != torch.int32 or not nodes.is_contiguous():
        raise ValueError("expected contiguous int32 parent nodes")
    off, tok, _ = levels[step]
    mapping = projection.token_to_column[step] if projection else tok
    stages = projection.stage_token_ids[step] if projection else None
    degree = levels[step][2].numel()
    keep = min(degree, k)
    if keep <= 4:
        ids = torch.empty((rows, keep), dtype=torch.int32, device=logits.device)
        edges = torch.empty_like(ids)
        _rank_rows[(rows,)](
            logits,
            nodes,
            off,
            tok,
            mapping,
            ids,
            edges,
            logits.stride(0),
            keep,
            64,
            projection is not None,
        )
        if keep < k:
            ids = torch.nn.functional.pad(ids, (0, k - keep))
            edges = torch.nn.functional.pad(edges, (0, k - keep), value=-1)
    else:
        ids, edges = _rank_wide(logits, nodes, levels[step], projection, step, k)
    return _score_catalog(logits, ids, edges >= 0, meta.temperatures, stages), edges


def advance(edges, parents, slots):
    """Parents and slots are the winning beam and local candidate rank."""
    return edges.flatten().index_select(0, parents * edges.shape[1] + slots)
