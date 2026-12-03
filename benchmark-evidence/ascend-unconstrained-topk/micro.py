import importlib.util
import json
import statistics
import subprocess
import time
from pathlib import Path

import torch
import torch_npu  # noqa: F401

from vllm_gr.ops.npu import unconstrained_topk as candidate_module

out = Path(__file__).resolve().parent
for tree, commit in [
    ("candidate", "dde43014ac5584d61f0504707f045d295a019c48"),
    ("baseline", "9fe264b63d2e6f99e385e13bccbece843e679ada"),
]:
    assert (
        subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=out / tree, text=True).strip()
        == commit
    )
assert Path(candidate_module.__file__).resolve().is_relative_to(out / "candidate")
spec = importlib.util.spec_from_file_location(
    "original_topk", out / "baseline/vllm_gr/ops/npu/unconstrained_topk.py"
)
original = importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)
orig = original.select_unconstrained_candidates
new = candidate_module.select_unconstrained_candidates
dev = "npu:0"
torch.manual_seed(42)


def emit(**data):
    print(json.dumps(data), flush=True)


def measure(old, new, iters):
    for _ in range(4):
        old()
        new()
    times = [[], []]
    for x in [0, 1, 1, 0] * 3:
        fn = (old, new)[x]
        torch.npu.synchronize()
        t = time.perf_counter_ns()
        for _ in range(iters):
            fn()
        torch.npu.synchronize()
        times[x].append((time.perf_counter_ns() - t) / 1000 / iters)
    return dict(
        baseline_us=statistics.median(times[0]),
        prototype_us=statistics.median(times[1]),
        block_us=times,
    )


for rows, cols, k in [(8, 8192, 128), (1024, 8192, 128), (8, 176128, 128), (8, 64, 128)]:
    cpu = torch.randn(rows, cols, dtype=torch.bfloat16)
    cpu[0, :] = 0
    cpu[1, ::7] = float("nan")
    cpu[2, :] = -float("inf")
    a = cpu.to(dev)
    temp = torch.tensor([0.0, 0.5, 1.0, 2.0] * (rows // 4), device=dev)
    old = lambda: orig(a, temp, k)
    candidate = lambda: new(a, temp, k)
    a1 = old()
    b1 = candidate()
    for field in ("token_ids", "logprobs", "valid_mask"):
        x, y = getattr(a1, field), getattr(b1, field)
        assert (
            x.dtype == y.dtype
            and x.shape == y.shape
            and x.is_contiguous()
            and y.is_contiguous()
            and torch.equal(x, y)
        )
    emit(
        kind="unconstrained_topk",
        rows=rows,
        cols=cols,
        k=k,
        parity=True,
        **measure(old, candidate, 8 if rows == 1024 else 30),
    )
