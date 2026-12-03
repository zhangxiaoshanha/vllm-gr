"""Summarize paired end-to-end OneRec timings in milliseconds."""

import json
from pathlib import Path

import numpy as np


def summarize(directory):
    samples = [json.loads(row) for row in (directory / "paired.jsonl").read_text().splitlines()]
    assert [row["index"] for row in samples] == list(range(1000))
    assert sum(row["order"] == ["base", "cand"] for row in samples) == 500
    baseline = np.array([row["base"] for row in samples])
    candidate = np.array([row["cand"] for row in samples])
    assert np.isfinite([baseline, candidate]).all() and min(baseline.min(), candidate.min()) > 0
    metrics = {}
    for name, q in [("mean", None), ("p50", 0.50), ("p95", 0.95), ("p99", 0.99)]:
        base, cand = (
            float(x.mean() if q is None else np.quantile(x, q)) for x in (baseline, candidate)
        )
        metrics[name] = {
            "baseline_ms": base,
            "candidate_ms": cand,
            "change_ms": cand - base,
            "change_percent": (cand / base - 1) * 100,
        }

    rng = np.random.default_rng(1029)
    block = 20
    differences = []
    for _ in range(40):
        starts = rng.integers(0, len(samples), (100, len(samples) // block, 1))
        indices = ((starts + np.arange(block)) % len(samples)).reshape(100, len(samples))
        differences.extend(
            np.quantile(candidate[indices], 0.99, axis=1)
            - np.quantile(baseline[indices], 0.99, axis=1)
        )
    return {
        "pairs": len(samples),
        "warmup_pairs": 12,
        "metrics": metrics,
        "p99_delta_ms_95pct_bootstrap": np.quantile(differences, [0.025, 0.975]).tolist(),
        "bootstrap_block_size_pairs": block,
        "bootstrap_resamples": len(differences),
    }


if __name__ == "__main__":
    directory = Path(__file__).resolve().parent
    print(json.dumps(summarize(directory), indent=2))
