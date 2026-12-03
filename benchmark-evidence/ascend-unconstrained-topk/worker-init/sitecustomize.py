"""Load the installed xLLM binding in spawned Ascend benchmark workers."""

import os
from pathlib import Path

import torch  # noqa: F401
import torch_npu  # noqa: F401

vendors = [entry for entry in os.environ["ASCEND_CUSTOM_OPP_PATH"].split(":") if entry]
xllm = next(entry for entry in vendors if Path(entry).name == "custom_xllm_math")
os.environ["ASCEND_CUSTOM_OPP_PATH"] = ":".join(
    [xllm, *(entry for entry in vendors if entry != xllm)]
)

import custom_ops_lib  # noqa: E402,F401
