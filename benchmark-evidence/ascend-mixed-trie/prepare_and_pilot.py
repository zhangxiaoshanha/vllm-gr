import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

import os
model = Path(os.environ["MODEL"]).resolve()
work = Path(os.environ["INPUTS"]).resolve()
work.mkdir(parents=True, exist_ok=True)
table = work / "constraint.safetensors"

def prepare():
    from tools.constraints.build_constraint_table import build_constraint_table
    from tools.constraints.build_constraint_triples import process_catalog
    sources = []
    for r in (0,1):
        catalog = [[f"<s_a_{a+r*128}>", f"<s_b_{b}>", f"<s_c_{c}>"] for a in range(128) for b in range(4) for c in range(4)]
        src, dst = work/f"catalog{r}.json", work/f"triples{r}.json"
        src.write_text(json.dumps(catalog))
        process_catalog(str(src),str(dst))
        sources.append({"trie_id":r,"triples_path":dst.name})
    manifest=work / "manifest.json"
    manifest.write_text(json.dumps({"tries":sources}))
    a,t,_ = build_constraint_table(triples_path=None, multi_trie_manifest_path=manifest, model=str(model),revision=None,output_path=table)
    (work/"digests.json").write_text(json.dumps({"artifact":a,"tokenizer":t}))

def bench(label):
    from vllm_gr.entrypoints.gr import GRLLM
    from vllm_gr.sampling_params import BeamSearchParams
    gr={"beam_graph_enabled":False, "prefill_graph_enabled":False, "worker_decision":True, "beam_width":[128]*3,
        "candidate_width":[128]*3, "max_decode_steps":3,"decode_graph_batch_size":8,"beam_batch_sizes":[1,2,4,8],
        "constraint_mode":"table","constraint_table":{"backend":"npu","max_top_k":128,"path":str(table),"format":"constraint_table_v2","digests":json.loads((work/"digests.json").read_text())}}
    scenarios={"interleaved":[0,1]*4,"grouped":[0]*4+[1]*4}
    rows={k:[] for k in scenarios}
    digests={}
    with GRLLM(model=str(model),gr=gr,attention_config={"backend":"CUSTOM"},trust_remote_code=True,
               async_scheduling=True, enable_prefix_caching=False,enable_chunked_prefill=False,max_model_len=512,max_num_batched_tokens=1024,
               max_num_seqs=128,max_logprobs=128,gpu_memory_utilization=0.60,enforce_eager=True,dtype="bfloat16") as llm:
        t=llm.get_tokenizer()
        catalogs=[{tuple(t.convert_tokens_to_ids(row)) for row in json.loads((work/f"catalog{r}.json").read_text())} for r in (0,1)]
        prompts=[{"prompt_token_ids":t.encode(f"Recommend video number {i}.",add_special_tokens=False)+[t.convert_tokens_to_ids("<|sid_begin|>")]} for i in range(8)]
        params=BeamSearchParams(beam_width=128,max_tokens=3,temperature=0.0,ignore_eos=True)
        for rep in range(16):
            for key in (list(scenarios) if rep%2==0 else list(reversed(scenarios))):
                ids=scenarios[key]
                start=time.perf_counter()
                result=llm.beam_search(prompts,params,trie_ids=ids,output_mode="compact")
                ms=(time.perf_counter()-start)*1000
                assert len(result)==8 and all(len(o.sequences)==128 for o in result)
                data=[[(list(s.token_ids),float(s.cumulative_logprob)) for s in o.sequences] for o in result]
                assert all(tuple(tokens) in catalogs[r] for r,rs in zip(ids,data) for tokens,score in rs)
                digest=hashlib.sha256(json.dumps(data).encode()).hexdigest()
                assert digests.setdefault(key,digest)==digest
                if rep>=4:
                    rows[key].append(ms)
            if rep in (0,3,15):
                print("completed",label,rep+1,flush=True)
    summary={k:{"median_ms":statistics.median(v),"samples_ms":v,"sha256_ranked_ids_and_scores":digests[k]} for k,v in rows.items()}
    (work / f"{label}.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary),flush=True)

if __name__=="__main__":
    if sys.argv[1]=="prepare":
        prepare()
    else:
        bench(sys.argv[1])
