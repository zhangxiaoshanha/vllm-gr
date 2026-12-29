# SPDX-License-Identifier: Apache-2.0
"""Final-stage selector microbenchmark. No model or graph-replay claims."""

import statistics
import time

import torch
import torch_npu  # noqa: F401

from tests.ascend.test_compact_trie import _layout
from vllm_gr.constraints.backend import ConstraintMetadata
from vllm_gr.platforms.npu.candidates import AscendConstraintBackend, _select_trie
from vllm_gr.platforms.npu.ops.experimental_csr import advance, select


def measure(fn):
    torch.npu.synchronize()
    t = time.perf_counter_ns()
    for _ in range(20):
        fn()
    torch.npu.synchronize()
    return (time.perf_counter_ns() - t) / 20000


def run(depth, degree, dense):
    rows, k, width = 512, 4, 1024
    dev = torch.device("npu:0")
    paths = [
        (0, a, *([11] * (depth - 2)), t)
        for a in range(128)
        for t in range(degree if dense or a == 0 else 4)
    ]
    backend = AscendConstraintBackend(
        _layout(paths, width), device=dev, max_top_k=k, max_rows=rows, dtype=torch.bfloat16
    )
    try:
        levels = backend._trie_levels[0]
        parents = (torch.arange(rows, device=dev) * 37) % rows
        slots = torch.zeros_like(parents)
        edge_bank = (
            (torch.arange(rows, device=dev, dtype=torch.int32) % 128)[:, None]
            .expand(rows, k)
            .contiguous()
        )
        prefix = torch.full((rows, depth), 11, dtype=torch.int32, device=dev)
        prefix[:, 0] = (parents % 128).int()
        meta = ConstraintMetadata(prefix, torch.ones(rows, device=dev), depth - 1, k)
        x = torch.randn((rows, width), device=dev, dtype=torch.bfloat16)

        def original():
            return _select_trie(x, meta, levels)

        def sparse():
            nodes = advance(edge_bank, parents, slots)
            return select(x, nodes, levels, meta)[0]

        ref, got = original(), sparse()
        for name in ("valid_mask", "token_ids", "logprobs"):
            torch.testing.assert_close(getattr(ref, name), getattr(got, name), rtol=0, atol=0)
        for _ in range(10):
            original()
            sparse()
        a, b = [], []
        for i in range(8):
            order = [(original, a), (sparse, b)]
            for fn, dest in order[:: 1 if i % 2 == 0 else -1]:
                dest.append(measure(fn))
        old, new = statistics.median(a), statistics.median(b)
        print(
            depth,
            degree,
            dense,
            round(old, 2),
            round(new, 2),
            round(old / new, 3),
            [round(v, 1) for v in a],
            [round(v, 1) for v in b],
            flush=True,
        )
    finally:
        backend.close()


torch.manual_seed(37)
for d in (5, 6):
    for degree, dense in ((4, True), (128, False), (1024, False), (1024, True)):
        run(d, degree, dense)
