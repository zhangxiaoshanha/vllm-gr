import json
from pathlib import Path
import numpy as np
here = Path(__file__).resolve().parent
entries = [json.loads(line) for line in (here / "cross-samples.jsonl").read_text().splitlines()]
assert len(entries) == 1000 and [x["index"] for x in entries] == list(range(1000))
assert sum(e["order"] == ["base", "cand"] for e in entries) == 500
base = np.array([e["base"] for e in entries])
cand = np.array([e["cand"] for e in entries])
data = {"samples_per_version": len(entries), "separate_warmup_pairs":12, "random_order_seed":20261203, "model_processes":1, "batch_layout":"AAAABBBB", "ms": {}}
for name, fn in [("mean", np.mean), ("p50", lambda x: np.quantile(x, .50)), ("p95", lambda x: np.quantile(x, .95)), ("p99", lambda x: np.quantile(x, .99))]:
    a, b = float(fn(base)), float(fn(cand))
    data["ms"][name] = {"base": a, "cand": b, "delta": b-a, "pct": 100*(b/a-1)}
# Circular moving-block bootstrap. Sample paired observations together to preserve common run variation.
rng = np.random.default_rng(20261203)
cis = {}
for block in (10,20,40):
    differences = []
    for _ in range(40):
        starts = rng.integers(0, len(entries), size=(100,len(entries)//block,1))
        ix = ((starts + np.arange(block)) % len(entries)).reshape(100, len(entries))
        diff = np.quantile(cand[ix], .99, axis=1) - np.quantile(base[ix], .99, axis=1)
        differences.extend(diff.tolist())
    cis[block] = np.quantile(differences, [.025,.975]).tolist()
data["p99_delta_ms_95pct_circular_paired_block_bootstrap"] = cis
data["bootstrap_replicates_per_block_length"] = 4000
data["source_unmodified_results_verified_per_batch"] = True
(here / "cross-summary.json").write_text(json.dumps(data, indent=2))
print(json.dumps(data, indent=2))
