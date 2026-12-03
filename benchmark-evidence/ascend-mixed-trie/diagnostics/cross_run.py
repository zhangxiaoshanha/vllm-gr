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
    with GRLLM(model=str(Path.home()/"models/OneRec-1.7B"), gr=gr, worker_extension_cls="cross_ext.GroupedCrossover", attention_config=dict(backend="CUSTOM"), trust_remote_code=True, async_scheduling=True, enable_prefix_caching=False, enable_chunked_prefill=False, max_model_len=512, max_num_batched_tokens=1024, max_num_seqs=128, max_logprobs=128, gpu_memory_utilization=0.60, enforce_eager=True, dtype="bfloat16") as llm:
        tok=llm.get_tokenizer()
        begin=tok.convert_tokens_to_ids("<|sid_begin|>")
        prompts=[{"prompt_token_ids":tok.encode(f"Recommend video number {i}.",add_special_tokens=False)+[begin]} for i in range(8)]
        params=BeamSearchParams(beam_width=128,max_tokens=3,temperature=0.0,ignore_eos=True)
        import random, time
        rng=random.Random(20261203)
        ordering=[("base","cand"), ("cand","base")]*500
        rng.shuffle(ordering)
        roots=[0]*4+[1]*4
        expected_hash=expected["grouped"]["sha256_ranked_ids_and_scores"]
        dst=Path(__file__).with_name("cross-samples.jsonl")
        with dst.open("x") as stream:
            for ix, order in enumerate([("base","cand"),("cand","base")]*6 + ordering):
                entry={"index":ix-12, "order":order}
                for variant in order:
                    assert llm.collective_rpc("trie_diag_set_variant", args=(variant,)) == [variant]
                    begin_ns=time.perf_counter_ns()
                    result=llm.beam_search(prompts, params, trie_ids=roots,output_mode="compact")
                    entry[variant]=(time.perf_counter_ns()-begin_ns)/1e6
                    ranked=[[(list(s.token_ids),float(s.cumulative_logprob)) for s in o.sequences] for o in result]
                    assert hashlib.sha256(json.dumps(ranked).encode()).hexdigest()==expected_hash
                if ix>=12:
                    stream.write(json.dumps(entry)+"\n")
                if (ix+1)%50==0:
                    stream.flush()
if __name__=="__main__":
    main()
