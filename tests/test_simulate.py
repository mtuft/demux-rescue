import numpy as np

from demux_rescue.simulate import degrade_hto, simulate_hto


def test_simulate_shapes_and_labels():
    hto, truth = simulate_hto(n_cells=500, n_donors=3, seed=0)
    assert hto.shape == (500, 3)
    assert set(truth.unique()) <= {"HTO_0", "HTO_1", "HTO_2", "doublet"}
    assert (hto.to_numpy() >= 0).all()


def test_simulate_is_reproducible():
    a, _ = simulate_hto(seed=5)
    b, _ = simulate_hto(seed=5)
    assert a.equals(b)


def test_degrade_reduces_counts_only_in_mask():
    hto, _ = simulate_hto(n_cells=1000, seed=0)
    degraded, mask = degrade_hto(hto, keep_fraction=0.1, cell_fraction=0.3, seed=1)
    assert degraded[mask].to_numpy().sum() < 0.3 * hto[mask].to_numpy().sum()
    assert np.array_equal(degraded[~mask].to_numpy(), hto[~mask].to_numpy())
