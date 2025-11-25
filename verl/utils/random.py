# Copyright 2025 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Utilities for keeping random number generators in sync.
"""

import os
import random
from typing import Callable

import numpy as np
import torch

__all__ = ["reset_all_seeds"]


def _maybe_seed_backend(backend: object, seed: int) -> None:
    """Best-effort seeding for torch backends like cuda, xpu or npu."""
    for fn_name in ("manual_seed_all", "manual_seed"):
        fn: Callable | None = getattr(backend, fn_name, None)
        if callable(fn):
            fn(seed)


def reset_all_seeds(seed: int) -> None:
    """Reset common RNG sources to a fixed seed."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        _maybe_seed_backend(torch.cuda, seed)
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        _maybe_seed_backend(torch.xpu, seed)
    if hasattr(torch, "npu") and torch.npu.is_available():
        _maybe_seed_backend(torch.npu, seed)
