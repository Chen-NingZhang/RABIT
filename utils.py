"""Reproducibility and runtime utility helpers for RABIT."""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def print_args(args) -> None:
    """Print parsed configuration key-value pairs."""
    for key, value in vars(args).items():
        print(f"{key}: {value}")


def set_random_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch random number generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def enable_deterministic_mode(max_threads: int = 4) -> None:
    """Configure deterministic PyTorch execution for reproducible experiments."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.set_num_threads(min(max_threads, os.cpu_count() or 1))
