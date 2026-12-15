"""Summarize synchronized selector latency. No model or RPC time is included."""

import json
import sys
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parent
sample = sys.argv[1]
assert sample in ("final", "repeat")
cases = [json.loads(line) for line in (root / f"{sample}.jsonl").read_text().splitlines()]
expected = {
    (b, b * w, layout) for b in (4, 8) for w in (1, 128) for layout in ("interleaved", "grouped")
}
rng = np.random.default_rng(20261215)
summary = []
for case in cases:
    info = case["info"]
    key = (info["batch"], info["rows"], info["layout"])
    expected.remove(key)
    assert info["exact"] and info["width"] == 8320 and info["pairs"] == 1000
    assert case["order"].count(0) == case["order"].count(1) == 500
    t = np.array(case["ms"])
    assert t.shape == (1000, 2) and (t > 0).all() and np.isfinite(t).all()
    np.testing.assert_allclose(t.mean(axis=0), info["mean"])
    for p in (50, 95, 99):
        np.testing.assert_allclose(np.percentile(t, p, axis=0), info[f"p{p}"])
    # Draw paired circular blocks of length 20. Preserve the randomized order within pairs.
    changes = []
    for _ in range(40):
        starts = rng.integers(0, 1000, size=(100, 50, 1))
        ix = ((starts + np.arange(20)) % 1000).reshape(100, 1000)
        p = np.percentile(t[ix], 99, axis=1)
        changes.extend((p[:, 1] - p[:, 0]).tolist())
    low, high = np.percentile(changes, [2.5, 97.5])
    info["p99_delta_ms_95pct_paired_block_bootstrap"] = [low, high]
    summary.append(info)
    print(
        key,
        " ".join(f"{x:.3f}" for k in ("p50", "p99") for x in info[k]),
        f"{info['delta_pct'][2]:+.2f}% [{low:+.3f}, {high:+.3f}]",
    )
assert not expected
target = root / ("summary.json" if sample == "final" else "repeat-summary.json")
target.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
