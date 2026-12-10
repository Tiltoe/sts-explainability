"""Shared utilities: configuration, seeding, device detection and I/O."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load the YAML configuration file.

    Args:
        path: Optional path; defaults to ``configs/config.yaml``.

    Returns:
        The parsed configuration as a nested dict.
    """
    import yaml

    path = Path(path) if path else ROOT / "configs" / "config.yaml"
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def set_seed(seed: int) -> None:
    """Fix every random generator used in the project.

    Args:
        seed: The seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:  # pragma: no cover - torch is a hard dependency
        pass


def get_device(prefer: str | None = None) -> str:
    """Return the best available device among CUDA, MPS and CPU.

    Args:
        prefer: Force a device (e.g. ``"cpu"``); honoured when available.

    Returns:
        A torch device string.
    """
    import torch

    if prefer == "cpu":
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def rescale_cosine(cos: np.ndarray | float) -> np.ndarray | float:
    """Map a cosine similarity in [-1, 1] to the STS scale [0, 5] (clipped).

    Args:
        cos: Cosine similarity value(s).

    Returns:
        Value(s) in [0, 5].
    """
    return np.clip(np.asarray(cos) * 5.0, 0.0, 5.0)


def save_json(obj: Any, path: str | Path) -> None:
    """Write ``obj`` to ``path`` as indented UTF-8 JSON, creating parents."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False, default=_json_default)


def load_json(path: str | Path) -> Any:
    """Read a JSON file."""
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _json_default(o: Any) -> Any:
    """Serialise numpy scalars/arrays for :func:`json.dump`."""
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"Not JSON serialisable: {type(o)}")
