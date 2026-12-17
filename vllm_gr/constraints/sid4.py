# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Compile sorted four-token paths into prefix rows for native Ascend."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from vllm_gr.config.models import SID4_TABLE_FORMAT, ConstraintTableSpec
from vllm_gr.config.validation import validate_tokenizer_digest
from vllm_gr.constraints.artifact import (
    _parse_safetensors_header,
    _read_artifact,
    _sha256_bytes,
)
from vllm_gr.constraints.table import (
    MAX_CONSTRAINT_TABLE_BYTES,
    ConstraintTableMetadata,
)


@dataclass(frozen=True)
class SID4Level:
    offsets: NDArray[np.int32]
    tokens: NDArray[np.int32]
    max_degree: int


@dataclass(frozen=True)
class SID4Table:
    metadata: ConstraintTableMetadata
    levels: tuple[SID4Level, ...]


def build_sid4_artifact(
    catalogs: Sequence[Sequence[Sequence[int]]], *, vocab_size: int, tokenizer_digest: str
) -> bytes:
    """Return safetensors bytes for pretokenized SIDs, one catalog per root."""
    from safetensors.numpy import save

    if not catalogs or not all(catalogs):
        raise ValueError("SID4 requires nonempty catalogs")
    if type(vocab_size) is not int or not 0 < vocab_size <= np.iinfo(np.int32).max:
        raise ValueError("invalid SID4 vocabulary size")
    if validate_tokenizer_digest(tokenizer_digest) is None:
        raise ValueError("SID4 requires a tokenizer digest")
    rows = []
    for root, catalog in enumerate(catalogs):
        for path in catalog:
            if len(path) != 4 or any(type(t) is not int or not 0 <= t < vocab_size for t in path):
                raise ValueError("SID4 paths must contain four in-vocabulary token IDs")
            rows.append((root, *path))
    paths = np.unique(np.asarray(rows, dtype=np.int32), axis=0)
    if paths.nbytes > MAX_CONSTRAINT_TABLE_BYTES:
        raise ValueError("SID4 table exceeds the payload limit")
    return save(
        {"paths": paths},
        metadata={
            "format": SID4_TABLE_FORMAT,
            "vocab_size": str(vocab_size),
            "tokenizer_digest": tokenizer_digest,
        },
    )


def load_sid4_table(config: ConstraintTableSpec, vocab_size: int) -> SID4Table:
    """Check a single bounded snapshot before any device allocation."""
    if config.format != SID4_TABLE_FORMAT or not config.path:
        raise ValueError("expected a SID4 table")
    data = _read_artifact(Path(config.path))
    if _sha256_bytes(data) != config.artifact_digest:
        raise ValueError("SID4 artifact digest mismatch")
    meta, header, offset = _parse_safetensors_header(data)
    if meta != {
        "format": SID4_TABLE_FORMAT,
        "vocab_size": str(vocab_size),
        "tokenizer_digest": config.tokenizer_digest,
    }:
        raise ValueError("SID4 format, vocabulary or tokenizer digest mismatch")
    size = len(data) - offset
    count, remainder = divmod(size, 5 * 4)
    if not count or remainder or size > MAX_CONSTRAINT_TABLE_BYTES:
        raise ValueError("invalid SID4 payload size")
    tensor = header.get("paths")
    if (
        set(header) != {"__metadata__", "paths"}
        or not isinstance(tensor, dict)
        or tensor != {"dtype": "I32", "shape": [count, 5], "data_offsets": [0, size]}
        # JSON booleans and floats can compare equal to integer dimensions.
        or any(type(x) is not int for x in tensor["shape"] + tensor["data_offsets"])
    ):
        raise ValueError("expected one int32 SID4 paths tensor with shape [N, 5]")
    paths = np.frombuffer(data, dtype="<i4", offset=offset).reshape(count, 5)
    if paths[:, 1:].min() < 0 or paths[:, 1:].max() >= vocab_size:
        raise ValueError("SID4 token outside vocabulary")
    roots = paths[:, 0]
    if roots[0] != 0 or (np.diff(roots.astype(np.int64)) > 1).any():
        raise ValueError("SID4 root IDs must be contiguous from zero")
    # Adjacent paths must increase at the first column where they differ.
    same = np.ones(count - 1, dtype=np.bool_)
    levels = []
    for column in range(5):
        values = paths[:, column]
        if (same & (values[1:] < values[:-1])).any():
            raise ValueError("SID4 paths must be sorted")
        changed = values[1:] != values[:-1]
        if column:
            # Each distinct (parent, token) is exactly one node at the next
            # level. Its edge index is its child ID, including across roots.
            starts = np.r_[True, ~same]
            same &= ~changed
            edges = np.r_[True, ~same]
            tokens = values[edges]
            offsets = np.r_[np.flatnonzero(starts[edges]), len(tokens)].astype(np.int32)
            levels.append(SID4Level(offsets, tokens, int(np.diff(offsets).max())))
        else:
            same &= ~changed
    if same.any():
        raise ValueError("duplicate SID4 path")
    metadata = ConstraintTableMetadata(
        format=SID4_TABLE_FORMAT,
        artifact_digest=config.artifact_digest,
        tokenizer_digest=meta["tokenizer_digest"],
        vocab_size=vocab_size,
        max_prefix1_degree=levels[1].max_degree,
        max_prefix2_degree=levels[2].max_degree,
        total_bytes=size,
        trie_count=int(roots[-1]) + 1,
    )
    return SID4Table(metadata, tuple(levels))
