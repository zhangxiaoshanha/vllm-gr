# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Load the optional A2 operator only from this installation."""

from pathlib import Path

import torch

torch.ops.load_library(str(Path(__file__).resolve().with_name("libsid_mlp.so")))
head = torch.ops.gr_sid_mlp.head.default
