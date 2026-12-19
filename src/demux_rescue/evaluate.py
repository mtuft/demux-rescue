"""Summaries and evaluation helpers."""
from __future__ import annotations

import numpy as np
import pandas as pd


def standardise_class(label: object) -> str:
    """Map any method's label to singlet / doublet / negative (donor names differ per method)."""
    s = str(label).strip().lower()
    if "doublet" in s or "multiplet" in s:
        return "doublet"
    if s in {"negative", "unassigned", "unknown", "uncertain", "nan", "none", ""}:
        return "negative"
    return "singlet"


def composition(calls: pd.Series) -> pd.Series:
    """Percentage of cells that are singlet / doublet / negative."""
    classes = calls.map(standardise_class)
    pct = classes.value_counts(normalize=True) * 100
    return pct.reindex(["singlet", "doublet", "negative"]).fillna(0.0).round(1)


def risk_coverage(confidence, correct) -> pd.DataFrame:
    """Accuracy as more cells are assigned, from most to least confident (coverage -> accuracy)."""
    order = np.argsort(-np.asarray(confidence, dtype=float), kind="stable")
    ok = np.asarray(correct, dtype=float)[order]
    n = np.arange(1, len(ok) + 1)
    return pd.DataFrame({"coverage": n / len(ok), "accuracy": np.cumsum(ok) / n})
