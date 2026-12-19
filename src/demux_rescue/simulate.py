"""Synthetic HTO count data with known donor and doublet truth.

Used for development, tests and the simulated-negatives validation:
real Platform data never leaves approved storage, so everything here runs on fake data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def simulate_hto(
    n_cells: int = 3000,
    n_donors: int = 4,
    doublet_rate: float = 0.08,
    signal: float = 200.0,
    background: float = 15.0,
    dispersion: float = 0.5,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.Series]:
    """Simulate an HTO count matrix (cells x hashtags) and the true label per cell.

    Truth is 'HTO_k' for a singlet from donor k, or 'doublet' for a cross-donor doublet.
    Counts are negative binomial (gamma-Poisson) around a background plus donor signal.
    """
    rng = np.random.default_rng(seed)
    donor = rng.integers(0, n_donors, n_cells)
    partner = (donor + rng.integers(1, n_donors, n_cells)) % n_donors
    is_doublet = rng.random(n_cells) < doublet_rate
    efficiency = rng.lognormal(mean=0.0, sigma=0.5, size=n_cells)  # per-cell staining efficiency

    mean = np.full((n_cells, n_donors), background, dtype=float)
    rows = np.arange(n_cells)
    mean[rows, donor] += signal * efficiency
    mean[rows[is_doublet], partner[is_doublet]] += signal * efficiency[is_doublet]

    lam = rng.gamma(shape=1.0 / dispersion, scale=mean * dispersion)
    counts = rng.poisson(lam)

    barcodes = [f"cell_{i:05d}" for i in range(n_cells)]
    columns = [f"HTO_{d}" for d in range(n_donors)]
    hto = pd.DataFrame(counts, index=barcodes, columns=columns)
    labels = np.array(columns)[donor].astype(object)
    labels[is_doublet] = "doublet"
    truth = pd.Series(labels, index=barcodes, name="truth")
    return hto, truth


def degrade_hto(
    hto: pd.DataFrame,
    keep_fraction: float = 0.1,
    cell_fraction: float = 0.3,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.Series]:
    """Simulate weak staining: binomially thin the HTO counts of a random subset of cells.

    Returns the degraded matrix and a boolean Series marking the degraded cells. These cells
    keep their known identity, so they act as 'simulated negatives' with ground truth.
    """
    rng = np.random.default_rng(seed)
    mask = rng.random(len(hto)) < cell_fraction
    values = hto.to_numpy().copy()
    values[mask] = rng.binomial(values[mask], keep_fraction)
    degraded = pd.DataFrame(values, index=hto.index, columns=hto.columns)
    return degraded, pd.Series(mask, index=hto.index, name="degraded")
