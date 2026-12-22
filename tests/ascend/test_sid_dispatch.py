# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Dispatch smoke tests with no device library installed."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from vllm_gr.platforms.npu.ops import xattention

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def test_native_output_binding_versions(monkeypatch: pytest.MonkeyPatch) -> None:
    from tools.npu.xattention_out import build
    from vllm_gr.ops.npu import _xattention_out
    from vllm_gr.platforms import compat

    versions = {
        "vllm": compat.SUPPORTED_VLLM_VERSION + "+empty",
        "torch": compat.SUPPORTED_NPU_TORCH_VERSION + "+cpu",
        "torch-npu": compat.SUPPORTED_TORCH_NPU_VERSION,
    }
    # A lookup of the external plugin would fail on the native CI image.
    monkeypatch.setattr(build.importlib.metadata, "version", versions.__getitem__)
    receipt = build.runtime_versions()
    assert receipt == versions == _xattention_out._runtime_versions()
    versions["torch-npu"] = "2.10.0.post7"
    assert receipt != _xattention_out._runtime_versions()
    with pytest.raises(RuntimeError, match="torch-npu"):
        build.runtime_versions()


def test_legacy_output_binding_versions(monkeypatch: pytest.MonkeyPatch) -> None:
    from tools.npu.xattention_out import build
    from vllm_gr.ops.npu import _xattention_out

    versions = {
        "vllm": "0.34.0+empty",
        "torch": "2.10.0+cpu",
        "torch-npu": "2.10.0.post7",
        "vllm-ascend": "0.34.0rc1",
    }
    monkeypatch.setattr(build.importlib.metadata, "version", versions.__getitem__)
    receipt = build.runtime_versions()
    assert receipt == versions == _xattention_out._runtime_versions()
    versions["vllm-ascend"] = "0.34.0rc2"
    assert receipt != _xattention_out._runtime_versions()
    with pytest.raises(ValueError, match="vllm-ascend"):
        build.runtime_versions()


def test_attention_no_duplicate_write_or_launch_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_gr.ops.npu import _xattention_out

    events = []
    x = torch.empty(2, 2, 128)
    k = torch.empty(2, 1, 128)
    suffix = torch.empty(1, 2, 1, 2, 128)
    args = (
        x,
        k,
        k.clone(),
        torch.empty(2, 1, 1, 1, 128),
        torch.zeros((1, 1), dtype=torch.int32),
        torch.ones(1, dtype=torch.int32),
        suffix,
        suffix.clone(),
        0,
        0.125,
    )
    out = torch.empty_like(x)

    def stock(*args: object) -> torch.Tensor:
        events.append("stock")
        return x

    def direct(*args: object) -> None:
        events.append("out")
        assert args[-1] is out

    ops = SimpleNamespace(x_attention=stock, cache_unshared_kv=lambda *a: events.append("cache"))
    monkeypatch.setattr(xattention, "_custom_ops", lambda: ops)
    monkeypatch.setattr(_xattention_out, "get_x_attention_out", lambda _: direct)
    assert xattention.xattention_decode(*args, out=out, appended=True) is out
    assert events == ["out"]
    # Output binding does not require a fused QKV producer.
    assert xattention.xattention_decode(*args, out=out) is out
    assert events == ["out", "cache", "out"]
    events.clear()
    assert xattention.xattention_decode(*args, out=x) is x
    assert events == ["cache", "stock"]

    monkeypatch.setattr(_xattention_out, "get_x_attention_out", lambda _: None)
    assert xattention.xattention_decode(*args, out=out, appended=True) is x
    assert events.pop() == "stock"

    def fail(*args: object) -> None:
        raise RuntimeError("after enqueue")

    monkeypatch.setattr(_xattention_out, "get_x_attention_out", lambda _: fail)
    with pytest.raises(RuntimeError, match="after enqueue"):
        xattention.xattention_decode(*args, out=out, appended=True)
    assert events == ["cache", "stock"]
