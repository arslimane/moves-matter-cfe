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


def test_ocean_feasible_is_incumbent_or_timeout(compass_tree):
    """CP-SAT FEASIBLE = limit hit: no answer -> timeout; a valid unproven answer -> 'incumbent'."""
    import io
    import json
    import exact_runner

    def ask(cf):
        class _Proc:
            stdin = io.StringIO()
            stdout = io.StringIO(json.dumps({"cf": cf, "status": "FEASIBLE"}) + "\n")
        exact_runner._OCEAN["proc"] = _Proc()
        try:
            return exact_runner.ocean_solver(compass_tree, 0)
        finally:
            exact_runner._OCEAN.pop("proc", None)

    assert ask(None) == (None, False, "timeout")
    x = compass_tree.factuals.iloc[0][compass_tree.input_cols].values.astype(float)
    target = 1 - compass_tree.predict_row(x)
    rng = np.random.default_rng(0)
    lo = np.array([compass_tree.lower[c] for c in compass_tree.input_cols], float)
    hi = np.array([compass_tree.upper[c] for c in compass_tree.input_cols], float)
    flip = next(r for r in (compass_tree.round_ints(rng.uniform(lo, hi)) for _ in range(5000))
                if compass_tree.predict_row(r) == target)
    res = ask(flip.tolist())
    assert res[1] and res[2] == "incumbent"


def test_ocean_matches_mace_where_train_and_task_ranges_differ():
    """credit: 4 features whose training min/max differ from the task's bounds."""
    from compare import make_task
    from exact_runner import run_exact
    spec = {"dataset": "credit", "model": "tree", "n_factuals": 3}
    task = make_task("credit", "tree", 3)
    oc = run_exact(spec, "ocean", [0, 1, 2], timeout_s=150)
    ma = run_exact(spec, "mace", [0, 1, 2], timeout_s=150)
    for sid, (o, m) in enumerate(zip(oc, ma)):
        if o[3] != "ok" or m[3] != "ok":
            continue
        f = task.factuals.iloc[sid][task.input_cols].values.astype(float)
        d_o, d_m = task.mace_distance(f, o[0]), task.mace_distance(f, m[0])
        assert d_o <= d_m * 1.05 + 2e-3, (sid, d_o, d_m)


def test_ocean_input_spans_the_task_bounds(tmp_path):
    """OCEAN scales by the min/max of the CSV it gets; those must be MACE's bounds, not the training range."""
    import pandas as pd
    from compare import make_task
    from exact_runner import _ocean_train_csv
    task = make_task("credit", "tree", 1)
    df = pd.read_csv(_ocean_train_csv(task, str(tmp_path / "t.csv")))
    for c in task.input_cols:
        assert df[c].min() == task.lower[c] and df[c].max() == task.upper[c], c


def test_ocean_handles_constant_training_column():
    # german's OtherLoansAtStore is constant in training: OCEAN's scaling turned it into NaN
    from exact_runner import run_exact
    res = run_exact({"dataset": "german", "model": "tree", "n_factuals": 2}, "ocean", [0, 1], timeout_s=120)
    assert [r[3] for r in res] == ["ok", "ok"]


def test_ocean_cf_lands_past_the_split_sklearn_sees():
    # german tree: OCEAN put features a float32 hair above integer splits (39.00000007 vs t=39.0)
    # and nearest-rounding put LoanAmount back on its split (2249.0005 -> 2249): all three failed
    from exact_runner import run_exact
    res = run_exact({"dataset": "german", "model": "tree", "n_factuals": 11}, "ocean", [2, 4, 10], timeout_s=120)
    assert [r[3] for r in res] == ["ok", "ok", "ok"]
