import numpy as np

from demux_rescue.baselines import max_margin_call
from demux_rescue.evaluate import composition, risk_coverage, standardise_class
from demux_rescue.simulate import degrade_hto, simulate_hto


def test_baseline_is_accurate_on_clean_data():
    hto, truth = simulate_hto(n_cells=3000, seed=0)
    calls = max_margin_call(hto)
    assigned = calls["call"].str.startswith("HTO_")
    assert (calls["call"][assigned] == truth[assigned]).mean() > 0.95


def test_degradation_creates_negatives():
    hto, _ = simulate_hto(n_cells=3000, seed=0)
    degraded, _ = degrade_hto(hto, keep_fraction=0.05, cell_fraction=0.4, seed=1)
    clean_neg = composition(max_margin_call(hto)["call"])["negative"]
    deg_neg = composition(max_margin_call(degraded)["call"])["negative"]
    assert deg_neg > clean_neg + 10


def test_standardise_class():
    assert standardise_class("Doublet") == "doublet"
    assert standardise_class("negative") == "negative"
    assert standardise_class(np.nan) == "negative"
    assert standardise_class("donor_3") == "singlet"


def test_risk_coverage_ends_at_full_coverage():
    rc = risk_coverage([0.9, 0.5, 0.1], [1, 1, 0])
    assert rc["coverage"].iloc[-1] == 1.0
    assert rc["accuracy"].iloc[0] == 1.0
