import numpy as np

from our_method import observed_grid

POOL = np.array([0, 1.5, 2, 7, 7, 9.25, 11, 40, 41, 100, 3.3])


def test_observed_grid_values_are_observed():
    g = observed_grid(POOL, 5)
    assert len(g) <= 5
    assert set(g.tolist()) <= set(POOL.tolist())
    assert g.min() == POOL.min() and g.max() == POOL.max()


def test_observed_grid_small_pool_unchanged():
    pool = np.array([3.0, 1.0, 2.0])
    assert observed_grid(pool, 9).tolist() == [1.0, 2.0, 3.0]
