import numpy as np
from types import SimpleNamespace

from pair_scan import pair_scan


class Box:
    def predict(self, X):
        X = np.atleast_2d(X)
        return ((X[:, 0] >= 0.6) & (X[:, 1] >= 0.6)).astype(int)  # needs both features


def test_pair_scan_finds_two_feature_flip_and_bisects():
    b = Box()
    task = SimpleNamespace(_range=np.ones(2), black_box=b, round_ints=lambda v: v,
                           predict_row=lambda v: int(b.predict(v)[0]))
    f = np.zeros(2)
    pools = [np.linspace(0, 1, 11)] * 2
    cost, q = pair_scan(task, f, 0, bound=2.0, pools=pools)
    assert abs(cost - 1.2) < 1e-3 and q > 0  # bisection pulls each coordinate to the 0.6 boundary
    assert np.isnan(pair_scan(task, f, 0, bound=1.0, pools=pools)[0])  # nothing cheaper than the bound
