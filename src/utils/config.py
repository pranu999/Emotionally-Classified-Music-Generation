"""YAML configuration loading and deterministic random seeding."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any, Dict

import numpy as np
import yaml


def load_config(config_path: str | Path = "configs/default.yaml") -> Dict[str, Any]:
    """Load a YAML configuration file into a plain dictionary."""
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise ValueError(f"Expected YAML mapping at top level of {path}, got {type(cfg).__name__}")
    return cfg


def set_global_seed(seed: int) -> None:
    """Set Python, NumPy, and (if installed) PyTorch random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
