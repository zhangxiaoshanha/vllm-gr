# SPDX-License-Identifier: Apache-2.0
"""Paired fixed-depth OneRec CSR experiment, one real engine per depth."""

import hashlib
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import torch
import torch_npu  # noqa: F401
from transformers import AutoConfig, AutoTokenizer
from vllm.config import CompilationConfig, CompilationMode, CUDAGraphMode

from vllm_gr import GRLLM
from vllm_gr.config.models import TRIE_TABLE_FORMAT
from vllm_gr.constraints.artifact import build_trie_artifact
from vllm_gr.constraints.tokenizer_digest import compute_tokenizer_digest
from vllm_gr.platforms.npu.beam_runner import AscendBeamExecution
from vllm_gr.platforms.npu.ops import experimental_csr
from vllm_gr.sampling_params import BeamSearchParams


def run(depth, path, compact, width, single):
    model = os.environ["ONEREC_MODEL"]
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    vocab = tokenizer.get_vocab()
    digest = compute_tokenizer_digest(tokenizer)

    def token(i):
        return vocab[f"<s_a_{i}>"]

    # A wide root and one high-degree final node per root, other nodes narrow.
    catalogs = [
        [
            (token(a), *[token(1024 + root * 8 + i) for i in range(depth - 2)], token(t))
            for a in range(128)
            for t in range(1024 if a == 0 else 4)
        ]
        for root in range(2)
    ]
    data = build_trie_artifact(
        catalogs, vocab_size=AutoConfig.from_pretrained(model).vocab_size, tokenizer_digest=digest
    )
    path.write_bytes(data)
    gr = {
        "constraint_mode": "table",
        "constraint_table": {
            "path": str(path),
            "format": TRIE_TABLE_FORMAT,
            "backend": "auto",
            "max_top_k": width,
            "digests": {
                "artifact": "sha256:" + hashlib.sha256(data).hexdigest(),
                "tokenizer": digest,
            },
        },
        "beam_width": [width] * depth,
        "candidate_width": [width] * depth,
        "max_decode_steps": 6,
        "beam_batch_sizes": [1, 4],
        "worker_decision": True,
        "npu_stage_lm_head": compact,
        "beam_graph_enabled": True,
        "decode_graph_batch_size": 4,
        "prefill_graph_enabled": True,
        "prefill_token_buckets": [32, 128],
    }
    executions = []
    prev = AscendBeamExecution.__init__

    def record(self, *args, **kwargs):
        prev(self, *args, **kwargs)
        executions.append(self)

    with (
        patch.object(AscendBeamExecution, "__init__", record),
        GRLLM(
            model=model,
            dtype="bfloat16",
            enforce_eager=False,
            seed=0,
            additional_config={
                "ascend_gr": {"enable_sparse_trie": True, "enable_trie_projection": compact}
            },
            compilation_config=CompilationConfig(
                mode=CompilationMode.NONE, cudagraph_mode=CUDAGraphMode.NONE
            ),
            enable_prefix_caching=False,
            max_model_len=512,
            max_num_seqs=4,
            max_num_batched_tokens=1024,
            gpu_memory_utilization=0.5,
            block_size=128,
            enable_chunked_prefill=False,
            gr=gr,
        ) as llm,
    ):
        assert len(executions) == 1
        engine = executions[0]
        params = BeamSearchParams(
            beam_width=width, max_tokens=depth, temperature=0.7, ignore_eos=True
        )

        def stats():
            return llm.collective_rpc("get_gr_beam_graph_runtime_stats")[0]

        for batch in (4,) if single else (1, 4):
            roots = [0] * batch if single else [i % 2 for i in range(batch)]
            requests = [
                [
                    {"prompt_token_ids": [123] * 30 + [72 + i + seed, vocab["<|sid_begin|>"]]}
                    for i in range(batch)
                ]
                for seed in (0, 1, 2)
            ]

            def call(seed, requests=requests, roots=roots):
                return llm.beam_search(
                    requests[seed], params, trie_ids=roots, output_mode="compact"
                )

            def materialize(outputs):
                return [
                    [(tuple(s.token_ids), s.cumulative_logprob) for s in o.sequences]
                    for o in outputs
                ]

            engine._sparse_enabled = False
            reference = [materialize(call(i)) for i in range(3)]
            engine._sparse_enabled = True
            with patch.object(experimental_csr, "select", wraps=experimental_csr.select) as probe:
                for i in range(3):
                    assert materialize(call(i)) == reference[i]
                assert {c.args[3].current_step for c in probe.call_args_list} == set(range(depth))
                assert all((c.args[4] is not None) == compact for c in probe.call_args_list)
            samples = [[], []]
            for mode in (0, 1, 1, 0, 1, 0, 0, 1):
                engine._sparse_enabled = bool(mode)
                for i in range(4):
                    call(i % 3)
                before = stats()
                for i in range(16):
                    torch.npu.synchronize()
                    begin = time.perf_counter_ns()
                    result = call(i % 3)
                    torch.npu.synchronize()
                    samples[mode].append((time.perf_counter_ns() - begin) / 1e6)
                    assert materialize(result) == reference[i % 3]
                after = stats()
                assert after["fallbacks"] == before["fallbacks"]
                assert after["full_dispatches"] - before["full_dispatches"] == 16 * (depth - 1)
                assert after["replays"]["TND"] - before["replays"]["TND"] == 16
            a, b = map(statistics.median, samples)
            print(
                "RESULT",
                json.dumps(
                    {
                        "depth": depth,
                        "width": width,
                        "routing": roots,
                        "batch": batch,
                        "compact": compact,
                        "baseline": a,
                        "sparse": b,
                        "delta_pct": 100 * (b / a - 1),
                        "samples": samples,
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        run(
            int(sys.argv[1]),
            Path(tmp) / "trie.safetensors",
            bool(int(sys.argv[2])),
            int(sys.argv[3]),
            "--single" in sys.argv[4:],
        )
