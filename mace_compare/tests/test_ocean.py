import numpy as np


def test_ocean_matches_mace_on_tree():
    from compare import make_task
    from exact_runner import run_exact
    spec = {"dataset": "compass", "model": "tree", "n_factuals": 5}
    task = make_task("compass", "tree", 5)
    ids = list(range(5))
    oc = run_exact(spec, "ocean", ids, timeout_s=120)
    ma = run_exact(spec, "mace", ids, timeout_s=120)
    for sid, (o, m) in enumerate(zip(oc, ma)):
        assert o[3] == "ok" and m[3] == "ok", (sid, o[3], m[3])
        f = task.factuals.iloc[sid][task.input_cols].values.astype(float)
        assert task.predict_row(np.asarray(o[0])) != task.predict_row(f)
        d_o, d_m = task.mace_distance(f, o[0]), task.mace_distance(f, m[0])
        assert abs(d_o - d_m) <= 1e-3 + 0.05 * d_m, (sid, d_o, d_m)


def test_ocean_on_forest_runs():
    from exact_runner import run_exact
    res = run_exact({"dataset": "diabetes", "model": "forest", "n_factuals": 2}, "ocean", [0, 1], timeout_s=120)
    assert [r[3] for r in res] == ["ok", "ok"]
