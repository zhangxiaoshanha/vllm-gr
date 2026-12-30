# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Compare one loaded fixed-width, single-root SID model across selection policies.

Use the native Ascend runtime checkout on PYTHONPATH. The optional unsorted
variant is a diagnostic only, since a cumulative-score tie can change order.
"""

import argparse
import hashlib
import itertools
import json
import os
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import patch

import torch


class Selection:
    def __init__(self, depth, width):
        self.depth = depth
        self.width = width
        self.arm = "stock"
        self.calls = {}
        self.step = 0

    def install(self, stack, stable):
        from vllm_gr.platforms.npu.gr.beam import constraints as module

        if stable:
            from experimental_sid_rank import ordered

            from vllm_gr.platforms.npu.gr.beam import narrow_trie

            regular = narrow_trie.select_narrow_trie

            def route(logits, metadata, levels, projection):
                if self.arm == "ordered" and self.step:
                    return ordered(logits, metadata, levels, projection)
                return regular(logits, metadata, levels, projection)

            stack.enter_context(patch.object(narrow_trie, "select_narrow_trie", route))
        backend_type = module.AscendConstraintBackend
        native = backend_type.select_request
        order = module._select_legal_columns

        def select(backend, logits, request):
            step = request.step
            self.step = step
            if self.arm != "stock" and step:
                assert len(backend._trie_levels) == 1 and request.top_k == self.width
                levels = backend._trie_levels[0]
                assert len(levels) == self.depth and logits.shape[0] % self.width == 0
                degree = levels[step][2].numel()
                assert 0 < degree <= request.top_k
                request = replace(request, top_k=degree)
            result = native(backend, logits, request)
            assert result.token_ids.shape == (logits.shape[0], request.top_k)
            return result

        def rank(values, columns, k):
            counts = self.calls.setdefault(self.arm, [0] * self.depth)
            if not counts[self.step]:
                print("SHAPE", self.arm, self.step, tuple(values.shape), k, flush=True)
            counts[self.step] += 1
            if self.arm == "ordered" and self.step:
                assert values.dtype == torch.bool and columns.shape[1] == k
                return columns, values
            if self.arm == "direct" and self.step:
                assert columns.shape[1] == k
                valid = torch.isfinite(values)
                return columns.masked_fill(~valid, 0), valid
            return order(values, columns, k)

        stack.enter_context(patch.object(backend_type, "select_request", select))
        stack.enter_context(patch.object(module, "_select_legal_columns", rank))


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
    experiment = Selection(depth, width)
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
            arms = ["stock", "bounded", "ordered" if args.stable else "direct"]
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
                    if arm == "direct" and arm in arms:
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
                    orders = list(itertools.permutations(arms))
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
