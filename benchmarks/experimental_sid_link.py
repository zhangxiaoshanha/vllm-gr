# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Compare linked scoring and cumulative Beam preparation on one narrow SID model."""

import argparse
import hashlib
import itertools
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

import torch
import triton
import triton.language as tl
from experimental_sid_candidates import Selection
from vllm_ascend_native.ops.triton.candidate_topk import _restore_finite_scores

from vllm_gr.constraints.scoring import window_log_softmax
from vllm_gr.platforms.npu.gr.beam.narrow_trie import _next_node


@triton.jit
def _center(
    X,
    Temp,
    Out,
    Maxima,
    Divisors,
    N: tl.constexpr,
    Stride: tl.constexpr,
    TS: tl.constexpr,
    W: tl.constexpr,
    B: tl.constexpr,
    R: tl.constexpr,
):
    r = tl.program_id(0) * R + tl.arange(0, R)
    c = tl.arange(0, B)
    ok = (r[:, None] < N) & (c[None, :] < W)
    x = tl.load(X + r[:, None] * Stride + c[None, :], ok, other=-float("inf")).to(tl.float32)
    t = tl.load(Temp + r * TS, r < N, other=1.0).to(tl.float32)
    t = tl.where(t == 0, 1.0, t)
    peak = tl.max(x, axis=1)
    shift = tl.where(tl.abs(peak) < float("inf"), peak, 0.0)
    factor = tl.where(t > 1.0, 0.5, 1.0)
    out = x * factor[:, None] - (shift * factor)[:, None]
    tl.store(Out + r[:, None] * W + c[None, :], out, ok)
    tl.store(Maxima + r, peak, r < N)
    tl.store(Divisors + r, t * factor, r < N)


def normalize(x, temps):
    n, w = x.shape
    assert x.stride(1) == 1 and w <= 128
    buf = torch.empty((n, w), dtype=torch.float32, device=x.device)
    maxima = torch.empty((n, 1), dtype=torch.float32, device=x.device)
    div = torch.empty_like(maxima)
    _center[(triton.cdiv(n, 32),)](
        x,
        temps,
        buf,
        maxima,
        div,
        n,
        x.stride(0),
        int(temps.numel() != 1),
        w,
        max(8, triton.next_power_of_2(w)),
        32,
    )
    buf.div_(div)
    if x.device.type == "cpu":
        # Match window_log_softmax's CPU reduction in interpreter checks.
        normalizer = buf.exp().sum(dim=1, keepdim=True, dtype=torch.float64).log_()
        normalizer.masked_fill_(maxima == torch.inf, torch.nan)
        return buf.sub_(normalizer), maxima
    return buf.log_softmax(dim=1), maxima


@triton.jit
def _linked(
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
    PROBS,
    PEAK,
    STAGE_IDS,
    TEMPS,
    LOGPROBS,
    PREV,
    PREV_VALID,
    CUM,
    STRIDE: tl.constexpr,
    TEMP_STRIDE: tl.constexpr,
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
    safe = tl.maximum(selected - 1, 0)
    mapped = tl.load(STAGE_IDS + safe)
    score = tl.load(PROBS + row[:, None] * STRIDE + safe)
    peak = tl.load(PEAK + row)
    raw = tl.load(X + row[:, None] * SX + safe).to(tl.float32)
    t = tl.load(TEMPS + row * TEMP_STRIDE)
    score = _restore_finite_scores(score, raw, peak[:, None], t[:, None])
    score = tl.where(peak[:, None] == -float("inf"), -float("inf"), score)
    parent = tl.load(PREV + row)
    alive = tl.load(PREV_VALID + row) != 0
    combined = score + parent[:, None]
    keep = (
        (selected > 0) & alive[:, None] & (tl.abs(combined) < float("inf")) & (combined == combined)
    )
    tl.store(IDS + offset, tl.where(selected > 0, mapped, 0), write)
    tl.store(MASK + offset, selected > 0, write)
    tl.store(LOGPROBS + offset, tl.where(selected > 0, score, -1.0e20), write)
    tl.store(CUM + offset, tl.where(keep, combined, -float("inf")), write)


def linked(logits, metadata, levels, projection, prev, cumulative, use_center):
    n = logits.shape[0]
    step = metadata.current_step
    k = levels[step][2].numel()
    assert 1 <= step <= 3 and 1 <= k <= 8 and k == metadata.top_k
    ids = torch.empty((n, k), device=logits.device, dtype=torch.int32)
    valid = torch.empty_like(ids, dtype=torch.bool)
    stages = projection.stage_token_ids[step]
    window = logits[:, : stages.numel()]
    temp = metadata.temperatures
    assert temp.is_contiguous() and temp.numel() in (1, n)
    probs, peak = (normalize if use_center else window_log_softmax)(window, temp)
    lp = torch.empty_like(ids, dtype=torch.float32)
    blocks = [
        max(8, triton.next_power_of_2(layer[2].numel())) if i <= step else 8
        for i, layer in enumerate(levels)
    ]
    _linked[(triton.cdiv(n, 8),)](
        logits,
        metadata.prefix_token_ids,
        *levels[0][:2],
        *levels[1][:2],
        *levels[2][:2],
        *levels[step][:2],
        projection.token_to_column[step],
        ids,
        valid,
        probs,
        peak,
        stages,
        temp,
        lp,
        prev.scores,
        prev.valid_mask,
        cumulative,
        probs.stride(0),
        int(temp.numel() != 1),
        n,
        *metadata.prefix_token_ids.stride(),
        logits.stride(0),
        step,
        k,
        8,
        *blocks[:3],
        8,
    )
    return ids, lp, valid


def finish(previous, token_ids, cumulative, batch_size, output_width, workspace):
    from vllm_ascend_native.beam.state import BeamState
    from vllm_ascend_native.ops.triton.beam_kernel import _finalize_beams

    input_width = previous.width
    k = token_ids.shape[1]
    _, values, indices = workspace.scores_view(batch_size, input_width, k)
    torch.sort(cumulative, dim=1, descending=True, stable=True, out=(values, indices))
    steps = previous.steps + 1
    seq, scores, hist, valid, parents = workspace.output_view(
        previous, batch_size, output_width, steps, token_ids.dtype
    )
    assert previous.sequences.dtype == token_ids.dtype and previous.parent_history is not None
    _finalize_beams[(triton.cdiv(scores.numel(), 32),)](
        values,
        indices,
        token_ids,
        previous.sequences,
        previous.parent_history,
        seq,
        scores,
        hist,
        valid,
        parents,
        scores.numel(),
        input_width * k,
        input_width,
        k,
        output_width,
        steps,
        32,
    )
    return BeamState(seq, scores, hist, valid), parents


class Fusion(Selection):
    def install(self, stack, stable):
        from vllm_gr.platforms.npu.gr.beam import constraints as c
        from vllm_gr.platforms.npu.gr.beam import runner

        super().install(stack, True)
        invoke = c.AscendConstraintBackend._invoke
        advance = runner.advance_beams
        sample = runner.AscendBeamExecution._sample_stage
        self.pending = None
        self.owner = None

        def track(engine):
            self.owner = engine
            try:
                return sample(engine)
            finally:
                self.owner = None

        def score(backend, x, md, root):
            step = md.current_step
            if self.arm not in ("linked", "center") or not step:
                return invoke(backend, x, md, root)
            assert self.owner is not None and self.pending is None and root == 0
            prev = self.owner.beams
            assert prev.scores.numel() == len(x) and prev.steps == step
            levels = backend._trie_levels[root]
            proj = backend._active_stage_vocab(x)
            assert proj is not None and c._supports_narrow_trie(x, md, levels)
            ws = self.owner.runner.beam_workspace
            cumulative = ws.scores_view(prev.batch_size, prev.width, md.top_k)[0]
            tokens, lp, mask = linked(x, md, levels, proj, prev, cumulative, self.arm == "center")
            self.pending = (tokens, cumulative, ws, prev)
            self.calls[self.arm][step] += 1
            return c.ConstraintOutput(tokens, lp, mask)

        def update(prev, tokens, lp, mask, *, batch_size, output_width, workspace):
            if self.pending is None:
                return advance(
                    prev,
                    tokens,
                    lp,
                    mask,
                    batch_size=batch_size,
                    output_width=output_width,
                    workspace=workspace,
                )
            ids, cumulative, ws, parent = self.pending
            self.pending = None
            assert ids is tokens and ws is workspace and parent is prev
            return finish(prev, tokens, cumulative, batch_size, output_width, workspace)

        stack.enter_context(patch.object(runner.AscendBeamExecution, "_sample_stage", track))
        stack.enter_context(patch.object(c.AscendConstraintBackend, "_invoke", score))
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
    rows: list[tuple[int, ...]] = [
        (ids[f"<s_a_{a}>"], ids[f"<s_b_{b}>"], ids[f"<s_c_{c}>"])
        for a, b, c in itertools.product(range(width), range(4), range(4))
    ]
    if depth == 4:
        rows = [row + (ids[f"<s_a_{t}>"],) for row in rows for t in (0, 1)]
    data = build_trie_artifact(
        [rows],
        vocab_size=AutoConfig.from_pretrained(model, local_files_only=True).vocab_size,
        tokenizer_digest=digest,
    )
    path = tmp_path / "catalog.safetensors"
    path.write_bytes(data)
    experiment = Fusion(depth, width)
    with ExitStack() as stack:
        experiment.install(stack, args.stable)
        with GRLLM(
            model=model,
            dtype=dtype,
            enforce_eager=False,
            seed=0,
            compilation_config=CompilationConfig(
                mode=CompilationMode.VLLM_COMPILE,
                cudagraph_mode=CUDAGraphMode.NONE,
                compile_sizes=sorted({32, 128, width, width * 4}),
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
                npu_bsnd_capture_specs="32,1;128,4",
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
                "ascend_gr": {"enable_trie_projection": True, "enable_sid_fastpaths": True}
            },
        ) as llm:
            params = BeamSearchParams(
                beam_width=width, max_tokens=depth, temperature=0.7, ignore_eos=True
            )

            def stats() -> dict[str, Any]:
                status = llm.collective_rpc("get_gr_beam_graph_runtime_stats")[0]
                assert isinstance(status, dict)
                return status

            def decode(batch, seed):
                inputs = [
                    {"prompt_token_ids": [123] * 30 + [65 + seed + i, ids["<|sid_begin|>"]]}
                    for i in range(batch)
                ]
                torch.npu.synchronize()
                start = time.perf_counter_ns()
                result = llm.beam_search(inputs, params, output_mode="compact")
                values = [
                    [(tuple(seq.token_ids), seq.cumulative_logprob) for seq in out.sequences]
                    for out in result
                ]
                torch.npu.synchronize()
                elapsed = (time.perf_counter_ns() - start) / 1e6
                assert len(values) == batch and all(len(x) == width for x in values)
                return values, elapsed

            plan = [1, 4]
            refs = {}
            arms = ["stock", "ordered", "linked", "center"]
            before = stats()
            print(
                "BASE", digest, hashlib.sha256(data).hexdigest(), before["sid_decode"], flush=True
            )
            experiment.calls.clear()
            runs = dict.fromkeys(arms, 0)

            def one(arm, batch, seed):
                experiment.arm = arm
                values, elapsed = decode(batch, seed)
                runs[arm] += 1
                assert all(all(len(t) == depth for t, _ in seq) for seq in values)
                if arm == "stock":
                    refs.setdefault((batch, seed), values)
                ref = refs[batch, seed]
                if values != ref:
                    mismatch = next(
                        (i, j, a, b)
                        for i, (left, right) in enumerate(zip(ref, values))
                        for j, (a, b) in enumerate(zip(left, right))
                        if a != b
                    )
                    print("MISMATCH", arm, batch, seed, mismatch, flush=True)
                    if arm == "center" and arm in arms:
                        arms.remove(arm)
                        return None
                    raise AssertionError(arm)
                return round(elapsed, 5)

            for seed in range(8):
                for batch in plan if seed % 2 == 0 else plan[::-1]:
                    for arm in list(arms):
                        one(arm, batch, seed)
            print("CHECKS_OK", arms, depth, width, len(refs), flush=True)
            for batch in plan:
                for arm in list(arms):
                    for seed in range(8):
                        if one(arm, batch, seed) is None:
                            break
                for pair in range(args.pairs):
                    orders = (
                        [[arms[(a + j) % 4] for a in (0, 1, 3, 2)] for j in range(4)]
                        if len(arms) == 4
                        else list(itertools.permutations(arms))
                    )
                    order = orders[pair % len(orders)]
                    if args.reverse:
                        order = order[::-1]
                    for pos, arm in enumerate(order):
                        ms = [one(arm, batch, (i + pair) % 8) for i in range(args.samples)]
                        assert None not in ms
                        print(
                            "PAIR",
                            json.dumps(
                                dict(d=depth, w=width, b=batch, pair=pair, pos=pos, arm=arm, ms=ms)
                            ),
                            flush=True,
                        )
            after = stats()
            total = sum(runs.values())
            print("COUNTS", runs, experiment.calls, flush=True)
            assert after["fallbacks"] == before["fallbacks"]
            assert after["full_dispatches"] - before["full_dispatches"] == total * (depth - 1)
            assert after["replays"]["BSND"] - before["replays"]["BSND"] == total
            for arm, count in runs.items():
                if count:
                    assert experiment.calls[arm] == [count] * depth
            for batch in plan:
                hits = after["sid_decode"][f"{batch}:{width}"]
                assert hits["shorter"] == list(range(1, depth - 1))
                assert {"qkv", "xattention_out"} <= set(hits["operators"])
            print("MODEL_OK", depth, width, total, arms, after["sid_decode"], flush=True)
            experiment.arm = "stock"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--depth", choices=[3, 4], type=int, required=True)
    parser.add_argument("--width", choices=[32, 128], type=int, default=128)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--pairs", type=int, default=6)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--stable", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        compare(Path(directory), args)
