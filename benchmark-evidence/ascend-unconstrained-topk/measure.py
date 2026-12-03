import hashlib
import json
import random
import time
from pathlib import Path


def main():
    from vllm_gr.entrypoints.gr import GRLLM
    from vllm_gr.sampling_params import BeamSearchParams

    out = Path(__file__).parent
    gr = dict(
        beam_graph_enabled=False,
        prefill_graph_enabled=False,
        worker_decision=True,
        beam_width=[128] * 3,
        candidate_width=[128] * 3,
        max_decode_steps=3,
        decode_graph_batch_size=8,
        beam_batch_sizes=[1, 2, 4, 8],
        constraint_mode="none",
        sid_stage_vocab=True,
    )
    order = [("base", "cand"), ("cand", "base")] * 500
    random.Random(1027).shuffle(order)
    with GRLLM(
        model=str(Path.home() / "models" / "OneRec-1.7B"),
        gr=gr,
        worker_extension_cls="bench_ext.TopkCrossover",
        attention_config={"backend": "CUSTOM"},
        trust_remote_code=True,
        async_scheduling=True,
        enable_prefix_caching=False,
        enable_chunked_prefill=False,
        max_model_len=512,
        max_num_batched_tokens=1024,
        max_num_seqs=128,
        max_logprobs=128,
        gpu_memory_utilization=0.60,
        enforce_eager=True,
        dtype="bfloat16",
    ) as llm:
        tok = llm.get_tokenizer()
        prompts = [
            {
                "prompt_token_ids": tok.encode(
                    f"Recommend video number {i}.", add_special_tokens=False
                )
                + [tok.convert_tokens_to_ids("<|sid_begin|>")]
            }
            for i in range(8)
        ]
        p = BeamSearchParams(beam_width=128, max_tokens=3, temperature=0.0, ignore_eos=True)

        def run():
            t = time.perf_counter_ns()
            result = llm.beam_search(prompts, p, output_mode="compact")
            elapsed = (time.perf_counter_ns() - t) / 1e6
            assert len(result) == 8 and all(len(o.sequences) == 128 for o in result)
            rows = [
                [(list(s.token_ids), float(s.cumulative_logprob)) for s in o.sequences]
                for o in result
            ]
            return elapsed, hashlib.sha256(json.dumps(rows).encode()).hexdigest()

        shapes = {}
        expected = None
        for key in ("base", "cand"):
            assert llm.collective_rpc("topk_variant", args=(key, True)) == [key]
            _, digest = run()
            if expected is None:
                expected = digest
            assert expected == digest
            shapes[key] = llm.collective_rpc("topk_shapes")[0]
            assert len(shapes[key]) == 3 and [s[0] for s in shapes[key]] == [8, 1024, 1024], shapes
        (out / "geometry.json").write_text(
            json.dumps(
                dict(
                    shapes=shapes,
                    ranked_sha256=expected,
                    prompt_lens=[len(p["prompt_token_ids"]) for p in prompts],
                )
            )
        )
        with (out / "paired.jsonl").open("x") as f:
            for ix, variants in enumerate([("base", "cand"), ("cand", "base")] * 6 + order):
                row = dict(index=ix - 12, order=variants)
                for v in variants:
                    assert llm.collective_rpc("topk_variant", args=(v,)) == [v]
                    row[v], digest = run()
                    assert digest == expected
                if ix >= 12:
                    f.write(json.dumps(row) + "\n")
                    f.flush()


if __name__ == "__main__":
    main()
