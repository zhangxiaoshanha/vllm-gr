import itertools
import json
from pathlib import Path
import statistics
import tempfile
import time

import torch
from tests.constraints.test_npu_multi_trie import _Tokenizer
from vllm_gr.constraints.artifact_compiler import ConstraintTableArtifactCompiler
from vllm_gr.constraints.json_compiler import compile_relations_json
from vllm_gr.config import ConstraintBackendKind, ConstraintTableSpec
from vllm_gr.config.models import MULTI_TRIE_CONSTRAINT_TABLE_FORMAT
from vllm_gr.constraints.artifact import save_constraint_table_artifact
from vllm_gr.constraints.backend import ConstraintMetadata
from vllm_gr.constraints.loader import load_constraint_backend

def group_rows(backend, logits, meta, roots):
    order = sorted(range(len(roots)), key=roots.__getitem__)
    if all(i == j for i, j in enumerate(order)):
        return backend.select_for_rows(logits, meta, roots)
    ix = torch.tensor(order, device=logits.device)
    inverse = [0] * len(roots)
    for i, j in enumerate(order):
        inverse[j] = i
    back = torch.tensor(inverse, device=logits.device)
    grouped = ConstraintMetadata(meta.prefix_token_ids.index_select(0,ix), meta.temperatures, meta.current_step, meta.top_k)
    out = backend.select_for_rows(logits.index_select(0,ix), grouped, tuple(roots[j] for j in order))
    return type(out)(out.token_ids.index_select(0,back),out.logprobs.index_select(0,back),out.valid_mask.index_select(0,back))

def main():
    import ast, subprocess, inspect
    from vllm_gr.constraints.npu_backend import NPUConstraintBackend
    source = subprocess.check_output(['git','show','9fe264b63d2e6f99e385e13bccbece843e679ada:vllm_gr/constraints/npu_backend.py'],text=True)
    tree = ast.parse(source)
    method = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name=='select_for_rows')
    import __future__
    env = NPUConstraintBackend.select_for_rows.__globals__.copy()
    exec(compile(ast.Module([method],[]), 'baseline','exec',flags=__future__.annotations.compiler_flag),env)
    original = env['select_for_rows']
    dev=torch.device('npu:0')
    vocab_size=20000
    docs=[compile_relations_json([['0',str(1+j//128),str(10000+j+r)] for j in range(8192)]) for r in (0,1)]
    compiler=ConstraintTableArtifactCompiler(_Tokenizer(),vocab_size,tokenizer_digest='sha256:'+'b'*64)
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'table.safetensors'
        digest=save_constraint_table_artifact(compiler.compile_tries(docs),path)
        backend=load_constraint_backend(ConstraintTableSpec(enabled=True,backend=ConstraintBackendKind.NPU,format=MULTI_TRIE_CONSTRAINT_TABLE_FORMAT,path=str(path),artifact_digest=digest,tokenizer_digest='sha256:'+'b'*64,max_top_k=128), device=dev,vocab_size=vocab_size,dtype=torch.bfloat16,max_rows=1024,enable_npu_stage_vocab=True)
        for w in (1,128):
            rows=8*w
            logits=torch.randn((rows,backend.stage_vocab.vocab_size),device=dev,dtype=torch.bfloat16)
            prefix=torch.zeros((rows,3),device=dev,dtype=torch.int32)
            prefix[:,1]=1
            meta=ConstraintMetadata(prefix,torch.ones(1,device=dev),2,128)
            for label,keys in [('interleaved',(0,1)*4),('grouped',(0,0,0,0,1,1,1,1)),('single',(0,)*8)]:
                roots=tuple(k for k in keys for _ in range(w))
                baseline=lambda:original(backend,logits,meta,roots)
                candidate=lambda:backend.select_for_rows(logits,meta,roots)
                for _ in range(4): old=baseline();new=candidate()
                for key in ('token_ids','logprobs','valid_mask'): torch.testing.assert_close(getattr(old,key),getattr(new,key),rtol=0,atol=0)
                times={'baseline':[],'grouped':[]}
                for name,fn in [('baseline',baseline),('grouped',candidate),('grouped',candidate),('baseline',baseline)]*3:
                    torch.npu.synchronize(); t=time.perf_counter()
                    for _ in range(10): fn()
                    torch.npu.synchronize(); times[name].append((time.perf_counter()-t)*100)
                print(json.dumps(dict(layout=label,rows=rows,logits_width=logits.size(1),K=128,exact=True,ms={n:statistics.median(v) for n,v in times.items()},blocks=times)),flush=True)
        backend.close()
if __name__=='__main__': main()
