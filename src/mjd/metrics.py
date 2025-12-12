from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple
import numpy as np


def es95(x: np.ndarray) -> float:
    """Expected shortfall at 95% (left tail)."""
    x = np.asarray(x, dtype=float)
    q05 = float(np.quantile(x, 0.05))
    tail = x[x <= q05]
    return float(tail.mean()) if tail.size else q05


@dataclass(frozen=True)
class Summary:
    mean: float
    std: float
    es95: float


def summarize(x: np.ndarray) -> Summary:
    x = np.asarray(x, dtype=float)
    return Summary(mean=float(x.mean()), std=float(x.std()), es95=es95(x))
