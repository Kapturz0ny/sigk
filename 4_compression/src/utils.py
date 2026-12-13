"""Small shared helpers used across the compression pipeline."""

from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


def get_device(device: str | None = None) -> torch.device:
    """Returns the requested device or the best available one."""
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_yaml(path: Path) -> dict[str, Any]:
    """Loads a YAML configuration file."""
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with open(path, encoding="utf-8") as file:
        return yaml.safe_load(file)


def to_tensor(
    array: np.ndarray | torch.Tensor,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Converts a numpy array (or tensor) to a tensor with the requested dtype/device."""
    tensor = array if isinstance(array, torch.Tensor) else torch.as_tensor(np.asarray(array))
    if device is None:
        return tensor.to(dtype=dtype)
    return tensor.to(dtype=dtype, device=device)
