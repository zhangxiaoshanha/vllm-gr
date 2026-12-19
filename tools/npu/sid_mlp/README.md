# Optional Ascend SID MLP operator

Build this extension separately in the same activated Linux aarch64 environment
as the worker. It is never built during model startup. This implementation
targets Ascend 910B4, CANN 9.3.0, torch-npu 2.10.0.post7 and the ordered task
queue. Use a private build directory.

```sh
bash tools/npu/sid_mlp/build.sh "$PWD/build/sid"
export PYTHONPATH="$PWD/build/sid:$PYTHONPATH"
export TASK_QUEUE_ENABLE=1
```

The opt-in [worker setting](../../../docs/configuration/README.md#optional-ascend-sid-fast-paths)
uses only known unquantized Qwen3 Dense BF16 shapes. Gate/Up has shape
[12288, 2048] and Down has shape [2048, 6144]. The 128-row implementation
uses one staging slot per mixed core and schedules short tiles last. The
512-row implementation uses one slot and its own K traversal. Both target
20 cube cores. These dimensions are kernel contracts. A new shape requires
independent numerical and timing validation. Other shapes use native operators.

During initial load and drained weight reload, the worker temporarily enables
internal formats if torch-npu disabled them. It restores the previous setting
before graph capture, including on conversion errors. There is no need to set
a process-wide format override for inference.

The worker can import `vllm_gr_sid_mlp_ext` only when installed on its Python
path. If the binding cannot load or the FX pattern does not match, the model
keeps the native implementation. A native launch error propagates to the
caller. No retry follows a partially executed launch.

To require the operator in the device regression, set `ONEREC_MODEL` to the
local model directory and run from the repository root with the standard
xLLM dependencies available.

```sh
VLLM_GR_TEST_SID_MLP_REQUIRED=1 python -m pytest -c tests/ascend/pytest.ini \
  --confcutdir=tests/ascend tests/ascend/test_sid_onerec.py
```
