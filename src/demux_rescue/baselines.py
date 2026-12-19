"""Simple, transparent hashing baselines (the 'tuned baseline' to beat)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def top_two(hto: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Index of the strongest hashtag per cell, plus its count and the runner-up's count."""
    x = hto.to_numpy(dtype=float)
    order = np.argsort(x, axis=1)
    rows = np.arange(len(x))
    top_idx = order[:, -1]
    return top_idx, x[rows, top_idx], x[rows, order[:, -2]]


def max_margin_call(
    hto: pd.DataFrame, min_top: float = 30.0, doublet_ratio: float = 0.4
) -> pd.DataFrame:
    """Call each cell as a donor hashtag, 'doublet' or 'negative'.

    negative: strongest hashtag below min_top counts.
    doublet:  runner-up at least doublet_ratio x the strongest hashtag.
    Otherwise the cell is called as its strongest hashtag.
    Returns the call and a confidence (log ratio of strongest to runner-up).
    """
    top_idx, top, second = top_two(hto)
    call = np.array(hto.columns)[top_idx].astype(object)
    negative = top < min_top
    doublet = ~negative & (second >= doublet_ratio * top)
    call[doublet] = "doublet"
    call[negative] = "negative"
    confidence = np.log((top + 1.0) / (second + 1.0))
    return pd.DataFrame({"call": call, "confidence": confidence}, index=hto.index)
