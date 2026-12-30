# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Diagnostic multi-root controls for the native Ascend Trie selector.

Test only fixed-width, synchronized single-worker runs with static tables.
The branches share an engine, model weights, workload and scoring window.
"""

import argparse
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import torch
import triton
import triton.language as tl


@triton.jit
def _unary_edges(
    Logits,
    Nodes,
    Offset,
    Tokens,
    Map,
    Ids,
    Edges,
    Mask,
    N: tl.constexpr,
    SX: tl.constexpr,
    B: tl.constexpr,
):
    r = tl.program_id(0) * B + tl.arange(0, B)
    node = tl.load(Nodes + r, r < N, other=-1)
    safe = tl.maximum(node, 0)
    begin = tl.load(Offset + safe)
    end = tl.load(Offset + safe + 1)
    live = (node >= 0) & (begin < end)
    token = tl.load(Tokens + tl.where(live, begin, 0))
    col = tl.load(Map + token)
    x = tl.load(Logits + r * SX + col, r < N, other=0.0).to(tl.float32)
    valid = live & (x == x) & (tl.abs(x) < float("inf"))
    tl.store(Ids + r, tl.where(valid, col, 0), r < N)
    tl.store(Edges + r, tl.where(valid, begin, -1), r < N)
    tl.store(Mask + r, valid, r < N)


def unary(logits, nodes, level, mapping):
    n = len(nodes)
    assert (
        n == len(logits) and logits.stride(1) == 1 and nodes.is_contiguous() and len(level[2]) == 1
    )
    ids = torch.empty((n, 1), device=logits.device, dtype=torch.int32)
    edges = torch.empty_like(ids)
    mask = torch.empty_like(ids, dtype=torch.bool)
    _unary_edges[(triton.cdiv(n, 32),)](
        logits, nodes, *level[:2], mapping, ids, edges, mask, n, logits.stride(0), 32
    )
    return ids, edges, mask


def plan_buckets(layers, width):
    """Choose a common cutoff once per static catalog, outside timed selection.

    Each request uses one root and contains each live prefix at most once.
    At most 'slots' beams per request can exceed 'cut', even after pruning.
    """
    sizes = [sorted(off.diff().cpu().tolist(), reverse=True) for off, _, _ in layers]
    max_degree = max(row[0] for row in sizes)
    best = (width * max_degree, max_degree, 0)
    for slots in range(1, min(8, width - 1) + 1):
        cut = max((row[slots] if len(row) > slots else 0) for row in sizes)
        if cut:
            best = min(best, (width * cut + slots * max_degree, cut, slots))
    return best[1:]


def bucketed(logits, nodes, level, mapping, k, width, plan):
    """Stable per-parent selection. Full-window normalization remains unchanged."""
    off, tok, cols = level
    cut, slots = plan
    assert slots and cut < len(cols) and k <= len(cols)
    safe = nodes.clamp_min(0)
    start = off.index_select(0, safe)
    size = (off.index_select(0, safe + 1) - start).masked_fill(nodes < 0, 0)
    # topk only allocates distinct work rows. Extra slots process ordinary
    # rows again. Their results are identical and never affect tie breaking.
    wide = torch.topk((size > cut).view(-1, width).float(), slots, dim=1, sorted=False).indices
    base = torch.arange(wide.shape[0], device=logits.device, dtype=wide.dtype)
    rows = (wide + base[:, None] * width).flatten()

    def rank(x, begin, counts, columns):
        valid = columns < counts[:, None]
        indices = (begin[:, None] + columns).masked_fill(~valid, 0)
        tokens = tok.index_select(0, indices.flatten())
        local = mapping.index_select(0, tokens).view_as(indices)
        values = x.gather(1, local.long()).float()
        values.masked_fill_(~valid | ~torch.isfinite(values), -torch.inf)
        scores, order = torch.sort(values, dim=1, descending=True, stable=True)
        ok = torch.isfinite(scores[:, :k])
        return local.gather(1, order[:, :k]).masked_fill(~ok, 0), ok.contiguous()

    ids, valid = rank(logits, start, size, cols[:cut])
    if cut < k:
        ids = torch.nn.functional.pad(ids, (0, k - cut))
        valid = torch.nn.functional.pad(valid, (0, k - cut))
    big, mask = rank(
        logits.index_select(0, rows), start.index_select(0, rows), size.index_select(0, rows), cols
    )
    ids.index_copy_(0, rows, big)
    valid.index_copy_(0, rows, mask)
    return ids, valid


class Routes:
    def __init__(self, depth, width):
        self.depth, self.width = depth, width
        self.arm = "stock"
        self.backend = None
        self.starts = {}
        self.calls = {}
        self.unary_calls = 0

    def prepare(self, backend):
        if self.backend is backend:
            return
        self.backend = backend
        self.levels = []
        for layers in zip(*backend._trie_levels, strict=True):
            offsets = []
            tokens = []
            base = 0
            for off, tok, cols in layers:
                offsets.append(off[:-1] + base)
                tokens.append(tok)
                base += tok.numel()
                assert base < 2**31
            offsets.append(off[-1:] + (base - tok.numel()))
            self.levels.append(
                (
                    torch.cat(offsets),
                    torch.cat(tokens),
                    max((a[2] for a in layers), key=lambda t: t.numel()),
                )
            )
        assert len(self.levels) == self.depth
        self.plan = plan_buckets([levels[-1] for levels in backend._trie_levels], self.width)

    def install(self, stack):
        from vllm_gr.platforms.npu.gr.beam import constraints as c
        from vllm_gr.platforms.npu.gr.beam import runner

        baseline = c.select_compact_rows
        native = runner.advance_beams

        def route(logits, md, roots, select):
            if self.arm == "stock":
                return baseline(logits, md, roots, select)
            self.prepare(select.__self__)
            step = md.current_step
            self.calls.setdefault(self.arm, [0] * self.depth)[step] += 1
            projection = self.backend._active_stage_vocab(logits)
            assert projection is not None
            if step == 0 or self.arm == "merged":
                if roots not in self.starts:
                    self.starts[roots] = torch.tensor(
                        roots, device=logits.device, dtype=torch.int32
                    )
                nodes = self.starts[roots]
                live = torch.ones_like(nodes, dtype=torch.bool)
                first = 0
            else:
                assert self.phase + 1 == step and len(self.nodes) == logits.shape[0]
                if self.arm == "buckets" and step == self.depth - 1 and self.plan[1]:
                    self.phase = step
                    ids, mask = bucketed(
                        logits,
                        self.nodes,
                        self.levels[step],
                        projection.token_to_column[step],
                        min(md.top_k, len(self.levels[step][2])),
                        self.width,
                        self.plan,
                    )
                    return c._score_catalog(
                        logits, ids, mask, md.temperatures, projection.stage_token_ids[step]
                    )
                if self.arm in ("unary", "buckets") and len(self.levels[step][2]) == 1:
                    self.phase = step
                    ids, self.edges, mask = unary(
                        logits, self.nodes, self.levels[step], projection.token_to_column[step]
                    )
                    self.unary_calls += 1
                    return c._score_catalog(
                        logits, ids, mask, md.temperatures, projection.stage_token_ids[step]
                    )
                nodes = self.nodes
                live = nodes >= 0
                nodes = nodes.clamp_min(0)
                first = step
            self.phase = step
            for i in range(first, step + 1):
                off, tok, cols = self.levels[i]
                ix = off.index_select(0, nodes)[:, None] + cols
                legal = live[:, None] & (ix < off.index_select(0, nodes + 1)[:, None])
                ix = ix.masked_fill(~legal, 0)
                ids = tok.index_select(0, ix.flatten()).view_as(ix)
                if i < step:
                    matched = legal & (ids == md.prefix_token_ids[:, i, None])
                    live = matched.any(dim=1)
                    nodes = ix.masked_fill(~matched, 0).amax(dim=1)
            k = md.top_k
            if self.arm in ("slim", "unary", "buckets") and step:
                k = min(k, cols.numel())
            local = projection.token_to_column[step].index_select(0, ids.flatten()).view_as(ids)
            vals = logits.gather(1, local.long()).float()
            vals = vals.masked_fill(~legal | ~torch.isfinite(vals), -torch.inf)
            ranked, order = torch.sort(vals, dim=1, descending=True, stable=True)
            order = order[:, :k]
            valid = torch.isfinite(ranked[:, :k])
            chosen = local.gather(1, order).masked_fill(~valid, 0)
            if self.arm != "merged" and step < self.depth - 1:
                self.edges = ix.gather(1, order).masked_fill(~valid, -1)
            if chosen.shape[1] < k:
                pad = (0, k - chosen.shape[1])
                chosen = torch.nn.functional.pad(chosen, pad)
                valid = torch.nn.functional.pad(valid, pad)
                if self.arm != "merged" and step < self.depth - 1:
                    self.edges = torch.nn.functional.pad(self.edges, pad, value=-1)
            return c._score_catalog(
                logits, chosen, valid, md.temperatures, projection.stage_token_ids[step]
            )

        def update(prev, tokens, scores, valid, *, batch_size, output_width, workspace):
            state, parents = native(
                prev,
                tokens,
                scores,
                valid,
                batch_size=batch_size,
                output_width=output_width,
                workspace=workspace,
            )
            if self.arm in ("cursor", "slim", "unary", "buckets") and self.phase < self.depth - 1:
                assert self.edges.shape == tokens.shape
                _, _, order = workspace.scores_view(
                    batch_size, 1 if prev is None else prev.width, tokens.shape[1]
                )
                self.nodes = (
                    self.edges.reshape(batch_size, -1)
                    .gather(1, order[:, :output_width])
                    .masked_fill(~state.valid_mask, -1)
                    .flatten()
                )
            return state, parents

        stack.enter_context(patch.object(c, "select_compact_rows", route))
        stack.enter_context(patch.object(runner, "advance_beams", update))


def compare(tmp_path, args):
    from contextlib import ExitStack

    depth, width, dtype = args.depth, args.width, "bfloat16"
    from transformers import AutoConfig, AutoTokenizer
    from vllm.config import CompilationConfig, CompilationMode, CUDAGraphMode

    from vllm_gr import GRLLM
    from vllm_gr.constraints.artifact import build_trie_artifact
    from vllm_gr.constraints.tokenizer_digest import compute_tokenizer_digest
    from vllm_gr.sampling_params import BeamSearchParams

    model = os.environ["ONEREC_MODEL"]
    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    ids = tok.get_vocab()
    digest = compute_tokenizer_digest(tok)

    def token(i):
        return ids[f"<s_a_{i}>"]

    catalogs = [
        [
            (token(a), *[token(1024 + root * 8 + i) for i in range(depth - 2)], token(t))
            for a in range(128)
            for t in range(1024 if a == 0 else 4)
        ]
        for root in range(2)
    ]
    data = build_trie_artifact(
        catalogs,
        vocab_size=AutoConfig.from_pretrained(model, local_files_only=True).vocab_size,
        tokenizer_digest=digest,
    )
    path = tmp_path / "catalog.safetensors"
    path.write_bytes(data)
    experiment = Routes(depth, width)
    with ExitStack() as stack:
        experiment.install(stack)
        with GRLLM(
            model=model,
            dtype=dtype,
            enforce_eager=False,
            seed=0,
            compilation_config=CompilationConfig(
                mode=CompilationMode.NONE,
                cudagraph_mode=CUDAGraphMode.NONE,
            ),
            enable_prefix_caching=False,
            max_model_len=512,
            max_num_batched_tokens=1024,
            max_num_seqs=4,
            gpu_memory_utilization=0.5,
            block_size=128,
            enable_chunked_prefill=False,
            gr=dict(
                beam_width=[width] * depth,
                candidate_width=[width] * depth,
                beam_batch_sizes=[1, 4],
                max_decode_steps=depth,
                worker_decision=True,
                constraint_mode="table",
                npu_stage_lm_head=True,
                beam_graph_enabled=True,
                prefill_graph_enabled=True,
                prefill_token_buckets=[32, 128],
                decode_graph_batch_size=4,
                constraint_table=dict(
                    backend="platform",
                    format="constraint_trie_v1",
                    path=str(path),
                    max_top_k=width,
                    digests=dict(
                        artifact="sha256:" + hashlib.sha256(data).hexdigest(), tokenizer=digest
                    ),
                ),
            ),
            additional_config={
                "ascend_gr": {"enable_trie_projection": True, "enable_sid_fastpaths": False}
            },
        ) as llm:
            params = BeamSearchParams(
                beam_width=width, max_tokens=depth, temperature=0.7, ignore_eos=True
            )

            def stats():
                return llm.collective_rpc("get_gr_beam_graph_runtime_stats")[0]

            modes = ["stock", "merged", "cursor", "slim", "unary", "buckets"]
            before = stats()
            experiment.calls.clear()
            print("BASE", digest, hashlib.sha256(data).hexdigest(), flush=True)
            total = 0
            for layout, roots in [
                ("alternate", [0, 1, 0, 1]),
                ("together", [0, 0, 1, 1]),
                ("single", [0, 0, 0, 0]),
            ]:
                samples = [
                    [
                        {"prompt_token_ids": [123] * 30 + [72 + seed + i, ids["<|sid_begin|>"]]}
                        for i in range(4)
                    ]
                    for seed in range(4)
                ]
                refs = {}

                def call(mode, seed):
                    nonlocal total
                    experiment.arm = mode
                    torch.npu.synchronize()
                    t = time.perf_counter_ns()
                    res = llm.beam_search(
                        samples[seed], params, trie_ids=roots, output_mode="compact"
                    )
                    out = [
                        [(tuple(x.token_ids), x.cumulative_logprob) for x in seq.sequences]
                        for seq in res
                    ]
                    torch.npu.synchronize()
                    dt = (time.perf_counter_ns() - t) / 1e6
                    assert len(out) == 4 and all(len(x) == width for x in out)
                    if mode == "stock":
                        refs.setdefault(seed, out)
                    assert out == refs[seed], (mode, layout, seed)
                    total += 1
                    return round(dt, 5)

                for mode in modes:
                    for j in range(4):
                        call(mode, j)
                print("CHECKS_OK", layout, flush=True)
                for n in range(args.rounds):
                    for pos, index in enumerate([0, 1, 5, 2, 4, 3][:: (-1 if args.reverse else 1)]):
                        mode = modes[(index + n) % len(modes)]
                        values = [call(mode, (j + n) % 4) for j in range(args.samples)]
                        print(
                            "PAIR",
                            json.dumps(
                                dict(
                                    d=depth,
                                    w=width,
                                    b=4,
                                    layout=layout,
                                    pair=n,
                                    pos=pos,
                                    arm=mode,
                                    ms=values,
                                )
                            ),
                            flush=True,
                        )
            after = stats()
            print("COUNTS", experiment.calls, before["replays"], after["replays"], flush=True)
            for mode in modes[1:]:
                assert experiment.calls[mode] == [total // len(modes)] * depth
            assert experiment.unary_calls == 2 * (total // len(modes)) * (depth - 2)
            print("BUCKET_PLAN", experiment.plan, flush=True)
            assert experiment.plan[1] > 0
            assert after["fallbacks"] == before["fallbacks"]
            assert after["full_dispatches"] - before["full_dispatches"] == total * (depth - 1)
            assert after["replays"]["TND"] - before["replays"]["TND"] == total
            print("MODEL_OK", depth, width, total, flush=True)
            experiment.arm = "stock"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--depth", choices=[5, 6], type=int, required=True)
    parser.add_argument("--width", choices=[32, 128], type=int, default=128)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        compare(Path(directory), args)
