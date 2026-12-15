"""Rebased Ascend selector test. Run in the candidate with --base <upstream checkout>."""

import argparse
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import numpy as np
import torch
import torch_npu
import custom_ops_lib
import vllm_gr
from tests.constraints.test_multi_catalog_npu import _Tokenizer
from vllm_gr.constraints.artifact_compiler import ConstraintTableArtifactCompiler
from vllm_gr.constraints.json_compiler import compile_relations_json
from vllm_gr.constraints.backend import ConstraintMetadata
from vllm_gr.constraints.loader import _upload_npu_backend
from vllm_gr.platforms.npu.candidates import AscendConstraintBackend
from vllm_gr.constraints.npu_backend import NPUConstraintBackend

parser = argparse.ArgumentParser()
parser.add_argument("--base", type=Path, required=True)
parser.add_argument("--pairs", type=int, default=1000)
args = parser.parse_args()
assert args.pairs % 2 == 0
base = args.base.resolve()
new = Path(vllm_gr.__file__).resolve().parents[1]
assert new == Path.cwd().resolve()
for root, sha in [
    (base, "1cdbc6d7024ccbcba7e47957d876de8b6f34c1fb"),
    (new, "90bc3fb7ad8113003f25ae8706fcd0dcb06f8dca"),
]:
    assert subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip() == sha
    subprocess.run(["git", "diff", "--exit-code", "--quiet", "HEAD", "--"], cwd=root, check=True)
    print(sha, root, flush=True)


def orig(rel, cls):
    name = ".".join(Path(rel).with_suffix("").parts) + "_baseline"
    spec = importlib.util.spec_from_file_location(name, base / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    print(
        rel,
        hashlib.sha256((base / rel).read_bytes()).hexdigest(),
        hashlib.sha256((new / rel).read_bytes()).hexdigest(),
        flush=True,
    )
    return getattr(mod, cls).select_for_rows


orig_native = orig("vllm_gr/platforms/npu/candidates.py", "AscendConstraintBackend")
orig_old = orig("vllm_gr/constraints/npu_backend.py", "NPUConstraintBackend")
torch.manual_seed(77)
rng = random.Random(9021)
dev = torch.device("npu:0")
torch.npu.set_device(dev)
docs = [
    compile_relations_json([["0", str(1 + j // 128), str(10000 + j + r)] for j in range(8192)])
    for r in (0, 1)
]
table = ConstraintTableArtifactCompiler(
    _Tokenizer(), 20000, tokenizer_digest="sha256:" + "b" * 64
).compile_tries(docs)
op = custom_ops_lib.rec_constrained_topk


def calls(*args):
    ns.append(args[0].shape[0])
    return op(*args)


def check(a, b):
    for key in ("token_ids", "logprobs", "valid_mask"):
        torch.testing.assert_close(getattr(a, key), getattr(b, key), rtol=0, atol=0)


def run(kind, backend, original):
    width = backend.stage_vocab.vocab_size
    for B in (4, 8):
        for w in (128, 1):
            rows = B * w
            logits = torch.randn((rows, width), dtype=torch.bfloat16).to(dev)
            prefix = torch.zeros((rows, 3), dtype=torch.int32)
            prefix[:, 1] = 1 + torch.arange(rows) % 64
            meta = ConstraintMetadata(prefix.to(dev), torch.ones(1, device=dev), 2, 128)
            for layout, keys in [
                ("interleaved", (0, 1) * (B // 2)),
                ("grouped", (0,) * (B // 2) + (1,) * (B // 2)),
                ("single", (0,) * B),
            ]:
                roots = tuple(i for i in keys for _ in range(w))
                fns = (
                    lambda: original(backend, logits, meta, roots),
                    lambda: backend.select_for_rows(logits, meta, roots),
                )
                backend._op = calls
                ns.clear()
                ref = fns[0]()
                before = len(ns)
                ns.clear()
                cand = fns[1]()
                after = len(ns)
                backend._op = op
                check(ref, cand)
                assert int(ref.valid_mask.sum()) == rows * 128
                assert (before, after) == {
                    "interleaved": (B, 2),
                    "grouped": (2, 2),
                    "single": (1, 1),
                }[layout]
                info = dict(
                    backend=kind,
                    batch=B,
                    rows=rows,
                    layout=layout,
                    width=width,
                    calls=[before, after],
                    exact=True,
                )
                if kind == "legacy" or layout == "single":
                    print(json.dumps(info), flush=True)
                    continue
                for _ in range(12):
                    for fn in fns:
                        fn()
                torch.npu.synchronize()
                ab = [0, 1] * (args.pairs // 2)
                rng.shuffle(ab)
                ms = np.zeros((args.pairs, 2))
                gc.collect()
                gc.disable()
                try:
                    for i, x in enumerate(ab):
                        for j in (x, 1 - x):
                            fn = fns[j]
                            torch.npu.synchronize()
                            t = time.perf_counter_ns()
                            res = fn()
                            torch.npu.synchronize()
                            ms[i, j] = (time.perf_counter_ns() - t) / 1e6
                            del res
                finally:
                    gc.enable()
                check(fns[0](), fns[1]())
                p = np.percentile(ms, [50, 95, 99], axis=0)
                info.update(
                    pairs=args.pairs,
                    mean=ms.mean(axis=0).tolist(),
                    p50=p[0].tolist(),
                    p95=p[1].tolist(),
                    p99=p[2].tolist(),
                    delta_pct=((p[:, 1] / p[:, 0] - 1) * 100).tolist(),
                )
                print(json.dumps(info), flush=True)
                with open(os.environ["out"] + "/samples.jsonl", "a") as f:
                    print(json.dumps(dict(info=info, order=ab, ms=ms.tolist())), file=f)


ns = []
with torch.inference_mode():
    native = AscendConstraintBackend(
        table, device=dev, max_top_k=128, max_rows=1024, dtype=torch.bfloat16, op=op
    )
    native.prepare_stage_vocab(True)
    try:
        run("native", native, orig_native)
    finally:
        native.close()
    legacy, cases = _upload_npu_backend(
        table, device=dev, op=op, max_top_k=128, max_rows=1024, enable_npu_stage_vocab=True
    )
    legacy.verify(cases=cases, device=dev, dtype=torch.bfloat16, max_rows=1024)
    legacy.mark_ready()
    try:
        run("legacy", legacy, orig_old)
    finally:
        legacy.close()
print("DONE", flush=True)
