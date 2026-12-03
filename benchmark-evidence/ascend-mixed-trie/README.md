# Ascend mixed-Trie selection measurements

One Ascend 910B4, OneRec-1.7B BF16, V1 eager, batch size 8 and beam width 128. The two synthetic catalogs each contain 2,048 three-token SIDs. The layouts have the same prompts and catalog frequencies. Each result was compared to the reference for its own layout.

| Files | Contents |
| --- | --- |
| `rounds/*.jsonl`, `summary.json` | 4,000 timed offline batches in eight processes across two container lifetimes. Each process measured 250 batches per layout after 12 warmups per layout. The summary includes every process, four paired P99 comparisons, pooled distributions and per-container results. |
| `diagnostics/cross-samples.jsonl`, `diagnostics/cross-summary.json` | 1,000 randomized pairs for grouped inputs using a single model process. Each row gives the execution order and elapsed time for each implementation. The summary includes bootstrap intervals for the P99 difference. |
| `diagnostics/trace-*.json` | Real worker input runs and native selector calls at each of the three stages for both layouts and implementations. |
| `diagnostics/grouped_scan.json` | Host-only timing of the additional grouped-input check, with 10,000 samples per shape. |
| `selector.json` | Six synchronized selector microbenchmarks with all timing blocks and exact-output checks. |
| `pilot/*.json` | Smaller preliminary A/B with 24 timed batches per layout per implementation and the initial ranked-output reference. |
| `pr-head-smoke.json` | Four timed verification batches on the final PR head, fetched directly by the NPU container. Each layout also had one warmup. These samples are excluded from the A/B. |

The main A/B timed the complete offline `GRLLM.beam_search(..., output_mode="compact")` call. Catalog membership and the hash of ordered SID tokens and cumulative scores were checked after the timer. Both catalog layouts returned 128 beams per request. The reported percentiles use linear interpolation over the individual batch times. The candidate percentage change uses the baseline as denominator. Profiled calls are in separate runs.

## Reproduce the main run

On the validation container, FLA and xLLM each provide an OPP vendor. For the final checkout, the native tests passed with the xLLM directory first in `ASCEND_CUSTOM_OPP_PATH`, followed by the FLA vendor and its `op_api/lib` directory. For model workers we also imported `torch`, `torch_npu` and then `custom_ops_lib` with xLLM first during interpreter startup. This resolved the missing `aclnnRecConstrainedTopK` symbol without editing the checkout.

Use a prepared vLLM 0.30.0 / vLLM-Ascend 0.30.0rc2 environment with a working xLLM constrained TopK operator and access to OneRec-1.7B. The measured source was fork revision `d49615338b97d59ca21877c7ce4ea0633c3dd18f`, with the same image-specific xLLM vendor-loader adjustment in both trees. The candidate added the mixed-Trie change. The baseline and candidate backend files in `summary.json` match the Git blobs in the PR base and head byte-for-byte after hashing their contents with SHA-256. Model, tokenizer, artifact and measurement-driver fingerprints are recorded there.

Set `BENCH` to the absolute directory containing this README, `MODEL` to the model directory, `INPUTS` to the desired synthetic catalog directory, and `OUT` to an empty results directory. Set `PYTHONPATH` to start with the checkout under test each time you switch trees. Run the following in the prepared shell.

```bash
export VLLM_USE_V2_MODEL_RUNNER=0 VLLM_WORKER_MULTIPROC_METHOD=spawn HF_HUB_OFFLINE=1
export MODEL INPUTS
python "$BENCH/prepare_and_pilot.py" prepare
# Run on the baseline to produce the per-layout reference hashes.
python "$BENCH/prepare_and_pilot.py" baseline
```

From the matching source checkout, run the following once for each row of the schedule. Use the corresponding backend SHA-256 in `summary.json` for `BACKEND_HASH`.

```bash
PYTHONPATH="$PWD:${PYTHONPATH:-}" python "$BENCH/measure.py" \
  --model "$MODEL" --inputs "$INPUTS" --out "$OUT" --label "$LABEL" \
  --backend-hash "$BACKEND_HASH" --start "$START" --warmup 12 --samples 250
```

| Label | First layout |
| --- | --- |
| 01-base | interleaved |
| 02-cand | grouped |
| 03-cand | interleaved |
| 04-base | grouped |
| 05-cand | interleaved |
| 06-base | grouped |
| 07-base | interleaved |
| 08-cand | grouped |

Within each process the two layouts swap order every iteration. For the crossover confidence interval, run `python diagnostics/cross_summary.py` with NumPy installed. It reads the included pairs, recomputes the statistics and writes `diagnostics/cross-summary.json`. The tracer, crossover harness and microbenchmark sources accompany the recordings. The diagnostics scripts retain the input and checkout conventions used in the experiment.
