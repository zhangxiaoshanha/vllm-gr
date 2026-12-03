"""Measure one isolated offline OneRec process for the mixed-Trie A/B."""

import argparse
import hashlib
import json
import math
import os
import subprocess
import time
from pathlib import Path


def digest(value):
    return hashlib.sha256(json.dumps(value).encode()).hexdigest()


def measure(args):
    from vllm_gr.constraints import npu_backend
    from vllm_gr.entrypoints.gr import GRLLM
    from vllm_gr.sampling_params import BeamSearchParams

    checkout = Path.cwd().resolve()
    module = Path(npu_backend.__file__).resolve()
    assert module.is_relative_to(checkout), (checkout, module)
    source_hash = hashlib.sha256(module.read_bytes()).hexdigest()
    assert source_hash == args.backend_hash, (source_hash, args.backend_hash)
    model = args.model.resolve()
    inputs = args.inputs.resolve()
    digests = json.loads((inputs / "digests.json").read_text())
    scenarios = {"interleaved": [0, 1] * 4, "grouped": [0] * 4 + [1] * 4}
    gr = {
        "beam_graph_enabled": False, "prefill_graph_enabled": False,
        "worker_decision": True, "beam_width": [128] * 3,
        "candidate_width": [128] * 3, "max_decode_steps": 3,
        "decode_graph_batch_size": 8, "beam_batch_sizes": [1, 2, 4, 8],
        "constraint_mode": "table",
        "constraint_table": {
            "backend": "npu", "max_top_k": 128, "format": "constraint_table_v2",
            "path": str(inputs / "constraint.safetensors"), "digests": digests,
        },
    }
    expected = json.loads((inputs / "baseline.json").read_text())
    expected_ids = {k: expected[k]["sha256_ranked_ids_and_scores"] for k in scenarios}
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    meta = {"label": args.label, "sha": subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip(),
        "checkout": str(checkout), "backend_sha256": source_hash, "inputs": digests,
        "warmup_per_layout": args.warmup, "samples_per_layout": args.samples,
        "starting_layout": args.start, "expected_ranked_sha256": expected_ids}
    with GRLLM(
        model=str(model), gr=gr, attention_config={"backend": "CUSTOM"},
        trust_remote_code=True, async_scheduling=True, enable_prefix_caching=False,
        enable_chunked_prefill=False, max_model_len=512, max_num_batched_tokens=1024,
        max_num_seqs=128, max_logprobs=128, gpu_memory_utilization=0.60,
        enforce_eager=True, dtype="bfloat16",
    ) as llm:
        tokenizer = llm.get_tokenizer()
        begin = tokenizer.convert_tokens_to_ids("<|sid_begin|>")
        prompts = [{"prompt_token_ids": tokenizer.encode(
            f"Recommend video number {i}.", add_special_tokens=False) + [begin]} for i in range(8)]
        meta["prompt_ids"] = [p["prompt_token_ids"] for p in prompts]
        meta["model"] = str(model)
        meta["config"] = gr
        catalogs = [{tuple(tokenizer.convert_tokens_to_ids(row)) for row in
                     json.loads((inputs / f"catalog{root}.json").read_text())} for root in (0, 1)]
        params = BeamSearchParams(beam_width=128, max_tokens=3, temperature=0.0, ignore_eos=True)
        ordered = list(scenarios) if args.start == "interleaved" else list(reversed(scenarios))
        with (out / f"{args.label}.jsonl").open("x") as stream:
            for rep in range(args.warmup + args.samples):
                for key in (ordered if rep % 2 == 0 else reversed(ordered)):
                    roots = scenarios[key]
                    started = time.perf_counter_ns()
                    result = llm.beam_search(prompts, params, trie_ids=roots, output_mode="compact")
                    elapsed = (time.perf_counter_ns() - started) / 1_000_000.0
                    assert math.isfinite(elapsed) and elapsed > 0
                    assert len(result) == 8 and all(len(o.sequences) == 128 for o in result)
                    rows = [[(list(s.token_ids), float(s.cumulative_logprob))
                             for s in o.sequences] for o in result]
                    assert all(tuple(ids) in catalogs[root] for root, batch in zip(roots, rows)
                               for ids, _ in batch)
                    assert digest(rows) == expected_ids[key], (args.label, rep, key)
                    if rep >= args.warmup:
                        record = {"index": rep - args.warmup, "layout": key, "ms": elapsed}
                        stream.write(json.dumps(record) + "\n")
                stream.flush()
                if (rep + 1) % 50 == 0:
                    print(f"{args.label} iteration {rep+1}/{args.warmup + args.samples}", flush=True)
    meta["completed"] = True
    temp = out / f"{args.label}.meta.tmp"
    temp.write_text(json.dumps(meta, indent=2))
    os.replace(temp, out / f"{args.label}.meta.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--backend-hash", required=True)
    parser.add_argument("--start", choices=["interleaved", "grouped"], required=True)
    parser.add_argument("--warmup", type=int, default=12)
    parser.add_argument("--samples", type=int, default=250)
    measure(parser.parse_args())
