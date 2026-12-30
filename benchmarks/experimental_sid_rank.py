# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Benchmark-only stable ranking for a compact Trie level with at most eight children."""

import itertools

import torch
import triton
import triton.language as tl

from vllm_gr.platforms.npu.gr.beam.narrow_trie import _next_node


@triton.jit
def _ordered_children(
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
    MASK,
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
    row = tl.minimum(r, N - 1)
    node = tl.full((BR,), 0, tl.int32)
    node, live = _next_node(O0, T0, PREFIX, row, node, r < N, 0, SR, SC, BR, B0)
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
    loc = tl.load(MAP + token).to(tl.int32)
    x = tl.load(X + row[:, None] * SX + loc).to(tl.float32)
    valid = valid & (tl.abs(x) < float("inf")) & (x == x)
    # Rank by the raw logit first, then the original child position. Invalid
    # and missing children occupy the tail in their original relative order.
    x = tl.where(valid, x, -float("inf"))
    gt = x[:, None, :] > x[:, :, None]
    tied = x[:, None, :] == x[:, :, None]
    before = col[None, :] < col[:, None]
    rank = tl.sum((gt | (tied & before[None, :, :])).to(tl.int32), axis=2)
    encoded = tl.where(valid, loc + 1, 0)
    selected = tl.sum(
        tl.where(rank[:, None, :] == col[None, :, None], encoded[:, None, :], 0), axis=2
    )
    offset = r[:, None] * WIDTH + col[None, :]
    write = (r[:, None] < N) & (col[None, :] < WIDTH)
    tl.store(IDS + offset, tl.maximum(selected - 1, 0), mask=write)
    tl.store(MASK + offset, selected > 0, mask=write)


def ordered(logits, metadata, levels, projection):
    n = logits.shape[0]
    step = metadata.current_step
    k = levels[step][2].numel()
    assert 1 <= step <= 3 and 1 <= k <= 8 and k == metadata.top_k
    ids = torch.empty((n, k), device=logits.device, dtype=torch.int32)
    valid = torch.empty_like(ids, dtype=torch.bool)
    blocks = [
        max(8, triton.next_power_of_2(layer[2].numel())) if i <= step else 8
        for i, layer in enumerate(levels)
    ]
    _ordered_children[(triton.cdiv(n, 8),)](
        logits,
        metadata.prefix_token_ids,
        *levels[0][:2],
        *levels[1][:2],
        *levels[2][:2],
        *levels[step][:2],
        projection.token_to_column[step],
        ids,
        valid,
        n,
        *metadata.prefix_token_ids.stride(),
        logits.stride(0),
        step,
        k,
        8,
        *blocks[:3],
        8,
    )
    return valid, ids


def verify():
    from types import SimpleNamespace

    from vllm_gr.platforms.npu.gr.beam.constraints import _select_legal_columns
    from vllm_gr.platforms.npu.gr.beam.narrow_trie import select_narrow_trie

    torch.manual_seed(374)
    device = "npu"

    def ivec(data):
        return torch.tensor(data, device=device, dtype=torch.int32)

    def level(counts, offset):
        offsets = list(itertools.accumulate(counts, initial=0))
        return (
            ivec(offsets),
            ivec([offset + j for count in counts for j in range(count)]),
            ivec(range(max(counts))),
        )

    mapping = ivec([i % 16 for i in range(128)])
    vocab = SimpleNamespace(token_to_column=[mapping] * 4)
    tested = 0
    for k in (1, 2, 3, 4, 5, 7, 8):
        for step in (1, 2, 3):
            levels = [level([2], 0)] + [level([1, 1], 16 * i) for i in range(1, step)]
            levels.append(level([k, max(1, k - 1)], 16 * step))
            while len(levels) < 3:
                levels.append(level([1], 48))
            for dtype in (torch.float16, torch.bfloat16):
                n = 19
                p = torch.zeros(n, 4, dtype=torch.int32, device=device)
                p[1::2, 0] = 1
                p[-1, 0] = 123
                p[:, 1] = 16
                p[:, 2] = 32
                md = SimpleNamespace(current_step=step, top_k=k, prefix_token_ids=p)
                x = torch.randn(n, 32, dtype=dtype, device=device)
                x[0] = 0
                x[1, 0] = float("nan")
                x[2, 0] = float("inf")
                x[3, :] = -float("inf")
                x[4, 0] = 0
                x[4, 1] = 2**-21
                x[5, :] = 0.25
                x[6, :] = torch.arange(32, device=device, dtype=dtype)
                x[7, :] = x[6, :].flip(0)
                vals, ids = select_narrow_trie(x, md, levels, vocab)
                ref, mask = _select_legal_columns(vals, ids, k)
                got_valid, got = ordered(x, md, levels, vocab)
                assert torch.equal(ref, got) and torch.equal(mask, got_valid), (
                    k,
                    step,
                    dtype,
                    ref.cpu(),
                    got.cpu(),
                    mask.cpu(),
                    got_valid.cpu(),
                )
                tested += 1
        print("RANK_CHECK", k, tested, flush=True)
    print("RANK_OK", tested, flush=True)


def check_rounding():
    from vllm_ascend_native.beam.state import advance_beams
    from vllm_ascend_native.ops.triton.beam_kernel import BeamAdvanceWorkspace

    from vllm_gr.platforms.npu.gr.beam.constraints import (
        _score_catalog,
        _select_legal_columns,
    )

    dev = torch.device("npu:0")
    for dtype in (torch.bfloat16, torch.float16):
        x = torch.tensor([[0.0, 2**-21, -2.0, -3.0]], dtype=dtype, device=dev)
        temps = torch.ones(1, device=dev)
        cols = torch.arange(2, dtype=torch.int32, device=dev)[None, :]
        stage = torch.arange(4, dtype=torch.int32, device=dev)
        work = BeamAdvanceWorkspace(1, 1, 2, 3, dev)
        values = x[:, :2].float().contiguous()
        paths = []
        for ordered_ids, valid in (
            _select_legal_columns(values, cols, 2),
            (cols, torch.isfinite(values)),
        ):
            prev, _ = advance_beams(
                None,
                cols[:, :1].contiguous(),
                torch.full((1, 1), -16.0, device=dev),
                torch.ones((1, 1), device=dev, dtype=torch.bool),
                batch_size=1,
                output_width=1,
                workspace=work,
            )
            result = _score_catalog(x, ordered_ids, valid, temps, stage)
            state, _ = advance_beams(
                prev,
                result.token_ids,
                result.logprobs,
                result.valid_mask,
                batch_size=1,
                output_width=1,
                workspace=work,
            )
            paths.append(
                (
                    state.sequences.cpu().tolist(),
                    state.scores.cpu().tolist(),
                    result.logprobs.cpu().tolist(),
                )
            )
        print("ROUNDING", dtype, paths, flush=True)


if __name__ == "__main__":
    check_rounding()
    verify()
