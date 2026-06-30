"""Seed fixing for reproducibility."""

import os
import random

import numpy as np
import torch


def fix_seed(seed: int = 42) -> None:
    """Fix all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    # Deterministic operations may slow training; enable if needed
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
