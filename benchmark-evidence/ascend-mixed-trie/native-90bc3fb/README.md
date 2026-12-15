# Ascend mixed-Trie selector on the native backend

This directory records a focused A/B on a single Ascend 910B4, driver 25.5.1,
CANN 9.2.1, Python 3.11.18, Torch 2.10.0 and torch-npu 2.10.0.post7.
The installed xLLM binding provides `custom_ops_lib.rec_constrained_topk`.
No OneRec forward, scheduler, RPC, graph replay or production data is involved.

The candidate is `90bc3fb7ad8113003f25ae8706fcd0dcb06f8dca` and the baseline
is its parent `1cdbc6d7024ccbcba7e47957d876de8b6f34c1fb`. Both were checked
out by Git on the device host. Each process loads the unmodified baseline
method by file path and invokes it on the same backend, tensors, tables and
operator as the candidate. Both implementations use the same underlying
contiguous selector. This isolates the change to host routing.

## Reproduce

Use separate, clean checkouts of the two revisions. Run from the candidate
with the GR dependencies, TorchNPU and xLLM available and the test directory
outside both checkouts. Set `EVIDENCE` to this directory and `BASE` to the
baseline checkout. Use a fresh output directory for each invocation.

```bash
export OMP_NUM_THREADS=1 PYTHONPATH="$PWD:${PYTHONPATH:-}"
for name in final repeat; do
    export out="$(mktemp -d)"
    python "$EVIDENCE/selector_ab.py" --base "$BASE" --pairs 1000
    cp "$out/samples.jsonl" "$out/$name.jsonl"
    cp "$EVIDENCE/summarize.py" "$out/"
    python "$out/summarize.py" "$name"
done
```

## Measurements

Each file contains eight cases. B4 and B8 refer to request counts. Each
request contributes either one row or 128 adjacent beam rows. Both sizes
use the third SID stage, BF16 logits of width 8,320, K=128, two synthetic
catalogs of 8,192 triples each, a broadcast temperature of 1 and varied
prefixes. The two catalogs alternate or form two contiguous groups.
The single-catalog control checks correctness and call count only.

The native selector has 12 untimed warmup pairs per case, then 1,000 pairs
with randomized, balanced baseline-first and candidate-first order. Each
sample includes a single selector call with device synchronization before
and after it. Logging, call counting and correctness checks are outside the
timers. Token IDs, log probabilities and validity masks are checked with zero
tolerance before and after timing. Both the native and earlier backends have
parity and operator call count checks. Only the native backend is timed.

`final.jsonl` and `repeat.jsonl` are consecutive runs in separate processes.
Each row of `ms` is [baseline, candidate] in milliseconds. The `order` vector
records which side ran first, with 0 representing baseline. The summaries
give each run separately. P99 intervals describe the difference in ms
(candidate minus baseline) from a paired circular block bootstrap, using
20-pair blocks and 4,000 resamples. They describe within-run variation.
Both runs used the same host, device, inputs and randomization seed.
The host also ran frontend environment preparation and tests during the
measurement window. The NPU had no other active workload at the checks.
