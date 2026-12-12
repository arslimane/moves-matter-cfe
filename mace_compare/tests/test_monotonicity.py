import numpy as np


class _Stub:
    input_cols = ["x0"]

    def predict_row(self, x):
        x0 = float(np.asarray(x)[0])
        return int(0.3 < x0 < 0.6 or x0 > 0.8)


def test_crossings_on_stub():
    from monotonicity_check import boundary_crossings
    assert boundary_crossings(_Stub(), np.array([0.0]), 0, 1.0) == 3
