import numpy as np

from plaus_metrics import cf_quality


def _col(task, name):
    return task.input_cols.index(name)


def test_gower_lower_on_data_than_off_data(german_tree):
    t = german_tree
    row = t._plaus_ref[0].copy()
    far = row.copy()
    for j, c in enumerate(t.input_cols):
        if c not in t.nominal_cols:
            far[j] = t.upper[c]
    assert cf_quality(t, row, row)["gower_knn"] < cf_quality(t, row, far)["gower_knn"]


def test_violation_counted(german_tree):
    t = german_tree
    f = t.factuals.iloc[0][t.input_cols].values.astype(float)
    assert cf_quality(t, f, f)["act_violations"] == 0
    younger = f.copy(); younger[_col(t, "Age")] -= 1
    assert cf_quality(t, f, younger)["act_violations"] == 1
    swapped = f.copy(); j = _col(t, "Gender"); swapped[j] = 1 - swapped[j]
    assert cf_quality(t, f, swapped)["act_violations"] == 1


def test_dist_nominal_indicator(german_tree):
    t = german_tree
    j = _col(t, "PurposeOfLoan")
    assert "PurposeOfLoan" in t.nominal_cols
    f = t.factuals.iloc[0][t.input_cols].values.astype(float)
    f[j] = t.lower["PurposeOfLoan"]
    a, b = f.copy(), f.copy()
    a[j] += 1; b[j] += 3
    assert np.isclose(cf_quality(t, f, a)["dist_nominal"], cf_quality(t, f, b)["dist_nominal"])
    assert cf_quality(t, f, a)["dist_nominal"] > 0


def test_build_row_has_quality_fields(diabetes_tree):
    from compare import evaluate
    from our_method import RGCF
    rows = evaluate(diabetes_tree, "our", RGCF(diabetes_tree).generate)
    for k in ("lof_outlier", "iforest_score", "gower_knn", "dist_nominal", "act_violations"):
        assert k in rows[0]


def _assert_ref_is_train_target(task):
    import numpy as np
    keys = {np.asarray(r, dtype=float).tobytes() for r in task.train_frame[task.input_cols].values}
    assert all(np.asarray(r, dtype=float).tobytes() in keys for r in task._plaus_ref)
    assert len(task._plaus_ref) == int((task.train_labels == 1).sum())


def test_plaus_ref_is_training_target_class_generic(diabetes_tree):
    _assert_ref_is_train_target(diabetes_tree)


def test_plaus_ref_is_training_target_class_mace(compass_tree):
    _assert_ref_is_train_target(compass_tree)
