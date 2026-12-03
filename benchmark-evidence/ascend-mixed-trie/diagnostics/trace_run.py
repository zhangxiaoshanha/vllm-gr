import hashlib, json, sys
from pathlib import Path
def main():
    from vllm_gr.constraints import npu_backend
    from vllm_gr.entrypoints.gr import GRLLM
    from vllm_gr.sampling_params import BeamSearchParams
    label = sys.argv[1]
    f = Path(npu_backend.__file__).resolve()
    assert f.is_relative_to(Path.cwd()), f
    actual_hash = hashlib.sha256(f.read_bytes()).hexdigest()
    assert actual_hash == {"base":"295233fbbcfd8dbe9bdb48b643a4f64cd2ec89c947037c623634275793a9aafc", "cand":"6a46c377806a8c9f78abc8935e5f8f3aceec5e8c13d8a3019c43bb37830a280d"}[label]
    inputs = Path.home() / "vgr-live/results/trie-onerec"
    digests = json.loads((inputs / "digests.json").read_text())
    expected = json.loads((inputs / "baseline.json").read_text())
    gr = dict(beam_graph_enabled=False, prefill_graph_enabled=False, worker_decision=True, beam_width=[128]*3, candidate_width=[128]*3, max_decode_steps=3, decode_graph_batch_size=8, beam_batch_sizes=[1,2,4,8], constraint_mode="table", constraint_table=dict(backend="npu", max_top_k=128, format="constraint_table_v2", path=str(inputs / "constraint.safetensors"), digests=digests))
    out = dict(label=label, backend_sha256=actual_hash, layouts={})
    with GRLLM(model=str(Path.home()/"models/OneRec-1.7B"), gr=gr, worker_extension_cls="trie_trace_ext.TrieTrace", attention_config=dict(backend="CUSTOM"), trust_remote_code=True, async_scheduling=True, enable_prefix_caching=False, enable_chunked_prefill=False, max_model_len=512, max_num_batched_tokens=1024, max_num_seqs=128, max_logprobs=128, gpu_memory_utilization=0.60, enforce_eager=True, dtype="bfloat16") as llm:
        tok=llm.get_tokenizer()
        begin=tok.convert_tokens_to_ids("<|sid_begin|>")
        prompts=[{"prompt_token_ids":tok.encode(f"Recommend video number {i}.",add_special_tokens=False)+[begin]} for i in range(8)]
        params=BeamSearchParams(beam_width=128,max_tokens=3,temperature=0.0,ignore_eos=True)
        for key, roots in {"grouped":[0]*4+[1]*4, "interleaved":[0,1]*4}.items():
            llm.collective_rpc("trie_diag_start")
            try:
                result=llm.beam_search(prompts,params,trie_ids=roots,output_mode="compact")
            finally:
                events=llm.collective_rpc("trie_diag_stop")[0]
            ranked=[[(list(s.token_ids),float(s.cumulative_logprob)) for s in o.sequences] for o in result]
            digest=hashlib.sha256(json.dumps(ranked).encode()).hexdigest()
            assert digest == expected[key]["sha256_ranked_ids_and_scores"]
            assert [e["rows"] for e in events] == [8,1024,1024], events
            out["layouts"][key] = dict(events=events, ranked_sha256=digest)
    Path(__file__).with_name(f"trace-{label}.json").write_text(json.dumps(out,indent=2))
if __name__ == "__main__":
    main()
