# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Single-sort candidate selection for narrow, compact fixed-depth tries."""

import torch
import triton
import triton.language as tl

from vllm_gr.constraints.scoring import INVALID_LOGIT

from .candidate_topk import _cores, _normalizer_sum, _scale


@triton.jit
def _next_node(
    OFF,
    TOK,
    PREFIX,
    row,
    node,
    ok,
    step: tl.constexpr,
    SR: tl.constexpr,
    SC: tl.constexpr,
    BR: tl.constexpr,
    BC: tl.constexpr,
):
    off = tl.load(OFF + node)
    end = tl.load(OFF + node + 1)
    child = off[:, None] + tl.arange(0, BC)[None, :]
    valid = ok[:, None] & (child < end[:, None])
    safe = tl.where(valid, child, 0)
    token = tl.load(TOK + safe)
    goal = tl.load(PREFIX + row * SR + step * SC)
    match = valid & (token == goal[:, None])
    # Use one-based addresses to keep the first edge distinguishable from a miss.
    chosen = tl.max(tl.where(match, safe + 1, 0), axis=1)
    return tl.maximum(chosen - 1, 0), chosen > 0


@triton.jit
def _finite_paths(
    X,
    PREFIX,
    O0,
    T0,
    O1,
    T1,
    O2,
    T2,
    OFF,
    TOK,
    MAP,
    IDS,
    VALS,
    N: tl.constexpr,
    SR: tl.constexpr,
    SC: tl.constexpr,
    SX: tl.constexpr,
    STEP: tl.constexpr,
    WIDTH: tl.constexpr,
    BR: tl.constexpr,
    B0: tl.constexpr,
    B1: tl.constexpr,
    B2: tl.constexpr,
    BC: tl.constexpr,
):
    r = tl.program_id(0) * BR + tl.arange(0, BR)
    live = r < N
    row = tl.minimum(r, N - 1)
    node = tl.full((BR,), 0, tl.int32)
    if STEP >= 1:
        node, live = _next_node(O0, T0, PREFIX, row, node, live, 0, SR, SC, BR, B0)
    if STEP >= 2:
        node, live = _next_node(O1, T1, PREFIX, row, node, live, 1, SR, SC, BR, B1)
    if STEP >= 3:
        node, live = _next_node(O2, T2, PREFIX, row, node, live, 2, SR, SC, BR, B2)
    col = tl.arange(0, BC)
    start = tl.load(OFF + node)
    stop = tl.load(OFF + node + 1)
    ix = start[:, None] + col[None, :]
    valid = live[:, None] & (ix < stop[:, None])
    token = tl.load(TOK + tl.where(valid, ix, 0))
    loc = tl.load(MAP + token)
    values = tl.load(X + row[:, None] * SX + loc)
    valid = valid & (values == values) & (tl.abs(values.to(tl.float32)) < float("inf"))
    dest = r[:, None] * WIDTH + col[None, :]
    mask = (r[:, None] < N) & (col[None, :] < WIDTH)
    tl.store(IDS + dest, token, mask=mask)
    tl.store(VALS + dest, tl.where(valid, values.to(tl.float32), -float("inf")), mask=mask)


@triton.jit
def _direct_emit(
    V,
    POS,
    IDS,
    TEMP,
    SUM,
    OID,
    OP,
    OM,
    W: tl.constexpr,
    K: tl.constexpr,
    BS: tl.constexpr,
    TS: tl.constexpr,
    INVALID: tl.constexpr,
):
    row = tl.program_id(0)
    k = tl.arange(0, BS)
    keep = (k < W) & (k < K)
    max_val = tl.load(V + row * W)
    temp = tl.load(TEMP + row * TS).to(tl.float32)
    total = tl.load(SUM + row)
    z = tl.log(total)
    z = tl.where((z == z) & (tl.abs(z) < float("inf")), z, 0.0)
    val = tl.load(V + row * W + k, mask=keep, other=-float("inf"))
    col = tl.load(POS + row * W + k, mask=keep, other=0).to(tl.int32)
    token = tl.load(IDS + row * W + col)
    score = _scale(val, max_val, temp)
    valid = keep & (score == score) & (tl.abs(score) < float("inf"))
    dest = row * K + k
    tl.store(OID + dest, tl.where(valid, token, 0), mask=k < K)
    tl.store(OP + dest, tl.where(valid, score - z, INVALID), mask=k < K)
    tl.store(OM + dest, valid, mask=k < K)


def select(logits, metadata, levels, projection):
    rows = logits.shape[0]
    step = metadata.current_step
    w = levels[step][2].numel()
    k = metadata.top_k
    ids = torch.empty((rows, w), dtype=torch.int32, device=logits.device)
    values = torch.empty_like(ids, dtype=torch.float32)
    blocks = [
        max(8, triton.next_power_of_2(level[2].numel())) if i <= step else 8
        for i, level in enumerate(levels)
    ]
    _finite_paths[(triton.cdiv(rows, 8),)](
        logits,
        metadata.prefix_token_ids,
        *levels[0][:2],
        *levels[1][:2],
        *levels[2][:2],
        *levels[step][:2],
        projection.token_to_column[step],
        ids,
        values,
        rows,
        *metadata.prefix_token_ids.stride(),
        logits.stride(0),
        step,
        w,
        8,
        *blocks[:3],
        blocks[step],
    )
    val, pos = torch.sort(values, dim=-1, descending=True, stable=True)
    temp = metadata.temperatures
    ts = 0 if temp.numel() == 1 else temp.stride(0)
    sums = values.new_empty(rows)
    cores = min(_cores(logits.device.index), rows)
    _normalizer_sum[(cores,)](values, temp, val, sums, rows, w, w, 1, ts, w, 1, 1024, cores)
    oid = ids.new_empty((rows, k))
    op = values.new_empty((rows, k))
    om = ids.new_empty((rows, k), dtype=torch.bool)
    _direct_emit[(rows,)](
        val,
        pos,
        ids,
        temp,
        sums,
        oid,
        op,
        om,
        w,
        k,
        max(8, triton.next_power_of_2(k)),
        ts,
        INVALID_LOGIT,
    )
    return oid, op, om
