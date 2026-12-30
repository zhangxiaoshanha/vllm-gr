# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Experimental A2 comparison. Use a single worker and fixed-width SID3/4 only.

The regular full and short graphs remain resident on both arms. The opt-in
terminal graph gathers previous rows inside each layer's QKV producer. It
borrows the unused front of the same compact bank for one layer at a time.
No session may overlap another. Invalid coverage aborts the benchmark.
"""

import argparse
import copy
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

from vllm_gr.platforms.npu.acl_graph import AscendGraphManager, DecodeGraph
from vllm_gr.platforms.npu.sid_capture import DecodeBindings
from vllm_gr.platforms.npu.sid_plan import CompactHistory


class ParentBindings(DecodeBindings):
    def start_capture(self):
        super().start_capture()
        self.consumed.clear()

    def parent_inputs(self, name):
        k, v = self.source[name]
        return dict(prev_k=k, prev_v=v, parent_ptr=self.parents, PARENT_WIDTH=k.shape[1])

    def consume(self, layer, query, key, value):
        ok = super().consume(layer, query, key, value)
        if ok:
            self.consumed.add(layer)
        return ok


def terminal_views(history):
    storage = history.storage
    kv, layers, batch, width, heads, steps, dim = storage.shape
    assert kv == 2 and dim == 128 and layers >= steps and steps in (2, 3)
    source = history.views[steps - 1]
    # Source starts one full plane group into the bank. Only borrow its prefix.
    spare = storage.view(-1)[: storage.numel() // steps]
    layer_size = batch * width * heads * steps * dim
    k, v = spare[: 2 * layer_size].view(2, batch, width, heads, steps, dim).unbind()
    assert v.data_ptr() + layer_size * storage.element_size() <= min(
        x.data_ptr() for pair in source.values() for x in pair
    )
    return {name: (k, v) for name in source}


class Experiment:
    def __init__(self):
        self.bindings = {}
        self.fused = False
        self.advances = 0
        self.replays = 0

    def capture(self, manager, batch, width):
        entry = manager.decode[batch, width]
        bank = entry.suffix_bank
        history = bank.compact
        if history is None:
            return
        steps = bank.steps
        caches = terminal_views(history)
        meta = replace(
            entry.metadata,
            suffix_caches=caches,
            step_tensor=torch.full_like(entry.metadata.step_tensor, steps),
        )
        stage = DecodeGraph(entry.ids, entry.positions, meta, bank)
        binding = ParentBindings.from_model(manager.runner.get_model(), meta)
        binding.parents = torch.zeros((batch, width), device=bank.storage.device, dtype=torch.int32)
        binding.source = history.views[steps - 1]
        binding.consumed = set()
        entry.shorter[steps] = stage
        manager._capture_bound_decode(stage, binding)
        assert stage.ready and binding.consumed == set(caches), (stage.hits, binding.consumed)
        self.bindings[id(history)] = (history, binding)
        print("CAPTURE", batch, width, steps, len(caches), sorted(stage.hits), flush=True)

    def switch(self, fused):
        assert self.bindings
        self.fused = fused
        for history, binding in self.bindings.values():
            last = history.storage.shape[-2]
            if fused:
                history.views[last] = binding.metadata.suffix_caches
            else:
                history.views.pop(last, None)

    def install(self, stack):
        capture = AscendGraphManager._capture_decode
        replay = AscendGraphManager._replay_decode
        advance = CompactHistory.advance

        def capture_pair(manager, batch, width):
            capture(manager, batch, width)
            self.capture(manager, batch, width)

        def route(history, parents, live):
            if self.fused and live + 1 == history.storage.shape[-2]:
                _, binding = self.bindings[id(history)]
                assert parents.shape == binding.parents.shape
                # The capture manager allocates its inputs in inference mode.
                # The host sampler may run outside that context.
                with torch.inference_mode():
                    binding.parents.copy_(parents)
                self.advances += 1
            else:
                advance(history, parents, live)

        def run(manager, ids, positions, metadata):
            output = replay(manager, ids, positions, metadata)
            if self.fused and metadata.decode_step + 1 == manager.steps:
                assert output is not None
                assert any(
                    metadata.suffix_caches is b.metadata.suffix_caches
                    for _, b in self.bindings.values()
                )
                self.replays += 1
            return output

        stack.enter_context(patch.object(AscendGraphManager, "_capture_decode", capture_pair))
        stack.enter_context(patch.object(AscendGraphManager, "_replay_decode", run))
        stack.enter_context(patch.object(CompactHistory, "advance", route))


class ParentLimit:
    """Benchmark a smaller candidate matrix without changing the retained beam.

    The single-root fixed schedule guarantees W parents and W survivors at all
    decode stages. Reduce only the rectangular padding before Beam advance.
    """

    def __init__(self, depth, width):
        self.depth = depth
        self.width = width
        self.fused = False
        self.calls = [0] * depth
        self.advances = self.replays = 0

    def switch(self, fused):
        self.fused = fused

    def install(self, stack):
        from vllm_gr.platforms.npu.candidates import AscendConstraintBackend

        select = AscendConstraintBackend.select_request

        def run(backend, logits, request):
            if not self.fused:
                return select(backend, logits, request)
            step = request.step
            assert len(backend._trie_levels) == 1 and request.top_k == self.width
            levels = backend._trie_levels[0]
            assert len(levels) == self.depth
            if step:
                degree = levels[step][2].numel()
                limit = min(request.top_k, degree)
                assert limit >= 1 and logits.shape[0] % self.width == 0
                if limit < request.top_k:
                    request = replace(request, top_k=limit)
                self.replays += int(step == self.depth - 1)
            else:
                self.advances += 1
            if self.calls[step] == 0:
                print("PARENT_LIMIT", step, request.top_k, self.width, flush=True)
            self.calls[step] += 1
            result = select(backend, logits, request)
            assert result.token_ids.shape == (logits.shape[0], request.top_k)
            return result

        stack.enter_context(patch.object(AscendConstraintBackend, "select_request", run))


class SelectionGraph:
    """Isolate host launch cost with the regular Trie and parent gather unchanged.

    This single-worker benchmark keeps one catalog and a fixed schedule. Replay
    scopes end before result packing, the host copy and request retirement.
    """

    def __init__(self):
        self.fused = False
        self.advances = self.replays = 0
        self.stages = {}

    def switch(self, fused):
        self.fused = fused

    def close(self):
        torch.npu.synchronize()
        for graph, *_ in self.stages.values():
            graph.reset()
        self.stages.clear()

    def install(self, stack):
        from vllm_gr.platforms.npu import beam_runner as runner

        sample = runner.AscendBeamExecution._sample_stage

        def run(execution):
            if not self.fused:
                return sample(execution)
            meta, view, scores, use_xllm = execution.pending
            assert execution._rejected_stage is None and not use_xllm
            assert execution._active_backend is not None and not any(execution.trie_ids)
            assert meta.beam_params.max_tokens in (3, 4)
            assert meta.beam_params.ignore_stop_tokens
            temp = execution._temperatures
            step = meta.stage_index
            key = view.batch_size, step
            prev = execution.beams
            history = execution._compact_history
            assert (prev is None) == (step == 0)
            assert not step or history is not None
            # Captured output banks alternate with the previous state. Only
            # replay with identical backing storage, layout, roots and version.
            signature = (
                id(execution.runner.beam_workspace),
                id(execution._active_backend),
                tuple(execution.trie_ids),
                id(history),
                view.output_width,
                view.candidate_top_k,
                tuple(scores.shape),
                scores.dtype,
                tuple(temp.shape),
                temp.dtype,
                tuple(
                    x.data_ptr()
                    for x in (prev.sequences, prev.scores, prev.parent_history, prev.valid_mask)
                    if x is not None
                )
                if prev is not None
                else (),
            )
            if key not in self.stages:
                start = time.perf_counter()
                probe = copy.copy(execution)
                staged = scores.clone()
                temperature = temp.clone()
                probe.pending = (meta, view, staged, False)
                probe._temperatures = temperature
                graph = torch.npu.NPUGraph()
                # Capture a previously warmed shape. Preserve the short prefix
                # if a backend executes the reorder while recording.
                backup = history.storage.clone() if step and not meta.is_last_stage else None
                torch.npu.synchronize()
                memory = torch.npu.memory_reserved()
                with patch.object(probe, "_terminal", lambda *_: None):
                    with torch.npu.graph(graph):
                        sample(probe)
                if backup is not None:
                    with torch.inference_mode():
                        history.storage.copy_(backup)
                torch.npu.synchronize()
                self.stages[key] = (graph, signature, staged, temperature, probe.beams)
                print(
                    "SELECT_CAPTURE",
                    key,
                    round(time.perf_counter() - start, 4),
                    torch.npu.memory_reserved() - memory,
                    flush=True,
                )
            graph, sig, staged, temperature, state = self.stages[key]
            assert sig == signature, (key, sig, signature)
            staged.copy_(scores)
            temperature.copy_(temp)
            graph.replay()
            execution.pending = None
            execution.beams = state
            execution.previous = meta
            output = runner.GRModelRunnerOutput.logical(view.request_ids)
            if meta.is_last_stage:
                self.replays += 1
                return execution._terminal(meta, view, output)
            if step == 0:
                self.advances += 1
            return runner.attach_stage_receipt(output, meta)

        stack.enter_context(patch.object(runner.AscendBeamExecution, "_sample_stage", run))


def micro():
    from types import SimpleNamespace

    from vllm_gr.platforms.npu.beam_state import PackedSuffixKV
    from vllm_gr.platforms.npu.ops.qkv_kernel import fused_qkv_rmsnorm_rope
    from vllm_gr.platforms.npu.sid_capture import bind_decode

    torch.manual_seed(1204)
    for dtype in [torch.bfloat16, torch.float16]:
        for batch, width, steps in [(1, 32, 2), (4, 128, 2), (1, 128, 3), (4, 32, 3)]:
            heads, dim, device = 8, 128, "npu:0"
            bank = PackedSuffixKV(
                tuple(map(str, range(4))),
                batch,
                width,
                heads,
                steps,
                dim,
                device=device,
                dtype=dtype,
            )
            history = bank.prepare_compact_history((width,) * (steps + 1))
            dst = terminal_views(history)
            step = torch.tensor([steps], dtype=torch.int32, device=device)
            meta = SimpleNamespace(step_tensor=step, beam_slots=step, suffix_caches=dst)
            q, k = [torch.randn(dim, dtype=dtype, device=device) for _ in range(2)]
            binding = ParentBindings(meta, {(q.data_ptr(), k.data_ptr()): "1"})
            binding.source = history.views[steps - 1]
            n = batch * width
            parents = torch.zeros((batch, width), dtype=torch.int32, device=device)
            binding.parents = parents
            cache = torch.randn((n, dim), dtype=dtype, device=device)
            positions = torch.arange(n, device=device, dtype=torch.long)
            x = torch.randn((n, 4096), dtype=dtype, device=device)

            def run():
                return fused_qkv_rmsnorm_rope(x, q, k, cache, positions, 2048, 1024, 1e-6)

            with bind_decode(binding):
                run()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    got = run()
            for i in range(4):
                x.normal_()
                bank.storage.normal_()
                parents.copy_(torch.randint(width, parents.shape, device=device))
                if i == 0:
                    parents.zero_()
                if i == 1:
                    parents.copy_(torch.arange(width - 1, -1, -1, device=device))
                ref = run()
                g.replay()
                assert all(torch.equal(a, b) for a, b in zip(ref, got))
                for source, out, now in zip(binding.source["1"], dst["1"], ref[1:]):
                    ix = parents.long().view(batch, width, 1, 1, 1).expand_as(source)
                    assert torch.equal(out[..., :-1, :], source.gather(1, ix))
                    assert torch.equal(out[..., -1, :], now.view(batch, width, heads, dim))
            print("MICRO_OK", dtype, batch, width, steps, flush=True)
            g.reset()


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
    if args.limit_children:
        experiment, trial = ParentLimit(depth, width), "bounded"
    elif args.selection_graph:
        experiment, trial = SelectionGraph(), "selection"
    else:
        experiment, trial = Experiment(), "parent"
    with ExitStack() as stack:
        experiment.install(stack)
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

            if args.selection_graph:
                stack.callback(experiment.close)
            plan = [1, 4]
            refs = {}
            before = stats()
            for seed in range(8):
                for batch in plan if seed % 2 == 0 else plan[::-1]:
                    experiment.switch(False)
                    values, _ = decode(batch, seed)
                    refs[batch, seed] = values
                    experiment.switch(True)
                    assert decode(batch, seed)[0] == values, (batch, seed)
            print("CHECKS_OK", depth, width, len(refs), flush=True)
            runs = 2 * len(refs)
            fused_runs = len(refs)
            for batch in plan:
                for fused in [False, True]:
                    experiment.switch(fused)
                    for i in range(8):
                        assert decode(batch, i)[0] == refs[batch, i]
                        runs += 1
                        fused_runs += int(fused)
                for pair in range(args.pairs):
                    for pos in (0, 1):
                        fused = bool((pos + pair + args.reverse) % 2)
                        experiment.switch(fused)
                        scores = []
                        for i in range(args.samples):
                            seed = (pair + i) % 8
                            values, elapsed = decode(batch, seed)
                            assert values == refs[batch, seed], (depth, batch, seed, pair, i)
                            scores.append(round(elapsed, 5))
                        print(
                            "PAIR",
                            json.dumps(
                                dict(
                                    d=depth,
                                    w=width,
                                    b=batch,
                                    pair=pair,
                                    pos=pos,
                                    arm=trial if fused else "stock",
                                    ms=scores,
                                )
                            ),
                            flush=True,
                        )
                        runs += len(scores)
                        fused_runs += int(fused) * len(scores)
            after = stats()
            assert after["fallbacks"] == before["fallbacks"]
            assert after["full_dispatches"] - before["full_dispatches"] == runs * (depth - 1)
            assert after["replays"]["BSND"] - before["replays"]["BSND"] == runs
            assert experiment.advances == experiment.replays == fused_runs
            if args.limit_children:
                assert experiment.calls == [fused_runs] * depth
            if args.selection_graph:
                assert len(experiment.stages) == 2 * depth
                experiment.close()
            print("MODEL_OK", depth, width, runs, fused_runs, after["sid_decode"], flush=True)
            experiment.switch(False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--micro", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--selection-graph", action="store_true")
    mode.add_argument("--limit-children", action="store_true")
    parser.add_argument("--depth", choices=[3, 4], type=int, default=4)
    parser.add_argument("--width", choices=[32, 128], type=int, default=128)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--pairs", type=int, default=6)
    parser.add_argument("--samples", type=int, default=24)
    args = parser.parse_args()
    if args.micro:
        micro()
    else:
        with tempfile.TemporaryDirectory() as directory:
            compare(Path(directory), args)
