# Ascend unconstrained TopK on OneRec-1.7B

The 910B4 selector ran faster in all three unpadded shapes. For end-to-end batch latency, P99 moved from 234.039 to 233.568 ms. The 95% interval for the difference was −2.145 to +0.242 ms, so this run does not establish a P99 improvement.

| Offline batch latency | Baseline (ms) | Candidate (ms) | Change |
| --- | ---: | ---: | ---: |
| Mean | 217.337 | 216.830 | −0.23% |
| P50 | 216.649 | 216.208 | −0.20% |
| P95 | 227.533 | 226.986 | −0.24% |
| P99 | 234.039 | 233.568 | −0.20% |

| Selector shape (rows × vocabulary), K=128 | Baseline (ms) | Candidate (ms) | Change |
| --- | ---: | ---: | ---: |
| 8 × 8,192 | 1.362 | 1.068 | −21.61% |
| 1,024 × 8,192 | 1.747 | 1.710 | −2.12% |
| 8 × 176,128 | 1.304 | 1.013 | −22.33% |
| 8 × 64 (padded control) | 1.255 | 1.249 | −0.43% |

## Measurement

The timing unit in `paired.jsonl` is one synchronous offline `beam_search` call with eight prompts. Each line holds one baseline time and one candidate time in milliseconds. `order` records which version ran first. The same worker, weights, and prompts were reused. Twelve warm-up pairs were discarded. The following 1,000 pairs were randomized with 500 in each order.

The host exposed one Ascend 910B4 with 32 GiB HBM. The software stack used CANN 9.2.1, driver 25.5.1, Python 3.11.18, PyTorch 2.10.0, torch-npu 2.10.0.post7, vLLM 0.30.0, vLLM-Ascend 0.30.0rc2, Triton-Ascend 3.6.0 and Transformers 5.25.1.

Both variants used the eager V1 runner with BF16, three stages, beam width 128, candidate width 128, and SID-stage vocabulary selection without catalog constraints. An untimed trace records the actual selector shapes in `geometry.json`. The worker switched the selector before starting the timer. After each call the driver checked all ranked token sequences and their cumulative log probabilities against a single reference digest. The fixed workload measures offline batch latency on one device. It excludes queueing and network latency.

`micro.jsonl` records BF16 selector timings in microseconds per call. For each shape, `block_us` contains six synchronized block means for the baseline and six for the candidate. The reported statistic is the median of each group. The fourth shape requires output padding in both versions. `prototype_us` is the candidate column in the raw file.

`prototype-micro.jsonl` holds the four earlier exploratory selector measurements from a separate 910B4 environment. All end-to-end measurements and `micro.jsonl` use the exact commits listed below.

## Reproduce

Use a configured Ascend environment with the model in `~/models/OneRec-1.7B`. The expected SHA-256 for the weights is `cabc217fad6129ab15643753b7f7a2d8791f245f8c25a51c87f92499c574628d`. Run the following from a fresh directory containing the benchmark Python files. Set the shell's Python interpreter to the configured environment first.

```bash
git clone --single-branch --branch perf/npu-topk-output https://github.com/zhangxiaoshanha/vllm-gr.git candidate
git -C candidate checkout --detach dde43014ac5584d61f0504707f045d295a019c48
git -C candidate worktree add --detach "$PWD/baseline" 9fe264b63d2e6f99e385e13bccbece843e679ada
export PYTHONPATH="$PWD/candidate:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_USE_V2_MODEL_RUNNER=0 VLLM_WORKER_MULTIPROC_METHOD=spawn HF_HUB_OFFLINE=1
python -c 'import vllm_gr; print(vllm_gr.__file__)'
python micro.py > micro.log
grep '^{' micro.log > micro.jsonl
PYTHONPATH="$PWD/worker-init:$PYTHONPATH" python measure.py
python stats.py > summary.json
```

The measured environment had the xLLM operator vendor first in `ASCEND_CUSTOM_OPP_PATH` and preloaded `torch`, `torch_npu`, then `custom_ops_lib` in spawned workers. The selector test itself uses PyTorch NPU operations. `stats.py` calculates percentiles and the 95% interval for the candidate-minus-baseline P99 difference using 4,000 paired circular block-bootstrap resamples with 20 pairs per block.

The following command passed all 245 regression cases from the candidate checkout on the same Notebook.

```bash
cd candidate
python -m pytest -q --run-slow tests/kernels/test_unconstrained_topk_npu.py \
    tests/v1/engine/test_npu_unconstrained_beam.py tests/ops/npu/test_npu_sid_stage_vocab.py
```
