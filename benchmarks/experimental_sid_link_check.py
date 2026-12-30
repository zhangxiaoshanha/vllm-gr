# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Synthetic input checks for compact ranking on Ascend or Triton's interpreter."""

import itertools
import os
from types import SimpleNamespace as NS

import torch
from experimental_sid_link import finish, linked
from vllm_ascend_native.beam.state import BeamState, advance_beams
from vllm_ascend_native.ops.triton.beam_kernel import BeamAdvanceWorkspace

from vllm_gr.platforms.npu.gr.beam import constraints as c

device = "cpu" if os.environ.get("TRITON_INTERPRET") == "1" else "npu:0"


def ivec(v):
    return torch.as_tensor(v, dtype=torch.int32, device=device)


def level(counts, base):
    return (
        ivec(list(itertools.accumulate(counts, initial=0))),
        ivec([base + i for cnt in counts for i in range(cnt)]),
        ivec(list(range(max(counts)))),
    )


def run(k, step, dtype):
    n = 16
    levels = (
        [level([2], 0)]
        + [level([1, 1], i * 16) for i in range(1, step)]
        + [level([k, max(1, k - 1)], step * 16)]
    )
    if len(levels) < 3:
        levels.append(level([1], 48))
    prefix = torch.zeros((n, 4), device=device, dtype=torch.int32)
    prefix[1::2, 0] = 1
    prefix[:, 1] = 16
    prefix[:, 2] = 32
    prefix[8, 0] = 6
    temps = torch.tensor([0.0, 0.7, 1.0, 2.0] * 4, device=device)
    x = torch.randn((n, 32), device=device, dtype=dtype)
    x[0] = 0.0
    x[6, 0] = 0.0
    x[6, 1] = 2**-21
    x[6, 2:] = -3.0
    x[2, 0] = 2**-21
    x[3] = float("-inf")
    x[4, 1] = float("inf")
    x[9, 0] = float("nan")
    md = NS(prefix_token_ids=prefix, current_step=step, temperatures=temps, top_k=k)
    projection = NS(
        token_to_column=[ivec([i % 16 for i in range(128)])] * 4,
        stage_token_ids=[ivec(list(range(16 * i, 16 * i + 8))) for i in range(4)],
    )
    ref = c._select_trie(x, md, levels, projection)
    prev = BeamState(
        prefix[:, :step].reshape(2, 8, -1).contiguous(),
        torch.randn(2, 8, device=device),
        torch.zeros((2, 8, step), dtype=torch.long, device=device),
        torch.ones(2, 8, dtype=torch.bool, device=device),
    )
    prev.valid_mask[0, 7] = False
    prev.scores[0, 6] = -16.0
    control = BeamAdvanceWorkspace(2, 8, 8, 5, torch.device(device))
    native, parents = advance_beams(
        prev,
        ref.token_ids,
        ref.logprobs,
        ref.valid_mask,
        batch_size=2,
        output_width=8,
        workspace=control,
    )
    ws = BeamAdvanceWorkspace(2, 8, 8, 5, torch.device(device))
    cum = ws.scores_view(2, 8, k)[0]
    for center in [False, True]:
        tokens, lp, mask = linked(x, md, levels, projection, prev, cum, center)
        assert torch.equal(ref.token_ids, tokens) and torch.equal(ref.valid_mask, mask)
        torch.testing.assert_close(
            ref.logprobs, lp, equal_nan=True, rtol=0, atol=1e-6 if center and device == "cpu" else 0
        )
        test, p = finish(prev, tokens, cum, 2, 8, ws)
        assert torch.equal(native.sequences, test.sequences) and torch.equal(parents, p)
        assert torch.equal(native.valid_mask, test.valid_mask)
        torch.testing.assert_close(
            native.scores,
            test.scores,
            equal_nan=True,
            rtol=0,
            atol=1e-6 if center and device == "cpu" else 0,
        )


if __name__ == "__main__":
    torch.manual_seed(129)
    count = 0
    for k, step, dtype in itertools.product(
        (1, 2, 3, 4, 8), (1, 2, 3), (torch.float16, torch.bfloat16)
    ):
        run(k, step, dtype)
        count += 1
        print("CHECK", device, k, step, dtype, flush=True)
    print("LINK_PASS", device, count, flush=True)
