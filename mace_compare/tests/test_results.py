def _row(seed, sample, dist):
    return dict(dataset="d", model="m", method="x", seed=seed, sample=sample, found=1, distance=dist)


def test_merge_keeps_other_seeds(tmp_path):
    from compare import merge_rows
    p = str(tmp_path / "ps.csv")
    merge_rows(p, [_row(0, 0, 0.1)])
    df = merge_rows(p, [_row(1, 0, 0.2)])
    assert len(df) == 2
    assert sorted(df["seed"].tolist()) == [0, 1]


def test_merge_replaces_same_seed(tmp_path):
    from compare import merge_rows
    p = str(tmp_path / "ps.csv")
    merge_rows(p, [_row(0, 0, 0.1)])
    df = merge_rows(p, [_row(0, 0, 0.3)])
    assert len(df) == 1
    assert df["distance"].iloc[0] == 0.3


def test_short_factual_set():
    from compare import evaluate
    from generic_task import GenericTask
    from our_method import RGCF
    task = GenericTask("diabetes", "tree", n_factuals=10_000)
    assert len(task.factuals) < 10_000
    rows = evaluate(task, "our", RGCF(task).generate)
    assert len(rows) == len(task.factuals)


def test_cli_defaults():
    from compare import build_parser
    a = build_parser().parse_args([])
    assert a.out == "_results_ijcai" and a.seeds == [0] and a.tag == "" and a.timeout == 200.0


def test_row_records_edit_magnitudes(diabetes_tree):
    import json
    import numpy as np
    from metrics import build_row
    t = diabetes_tree
    x = t.factuals.iloc[0][t.input_cols].values.astype(float)
    cf = x.copy()
    cf[1] += 10
    row = build_row(t, "m", 0, x, cf, True, 0.1)
    edit = json.loads(row["edit"])
    assert list(edit) == [t.input_cols[1]]
    assert abs(edit[t.input_cols[1]] - 10 / t._range[1]) < 1e-3
    assert build_row(t, "m", 0, x, None, False, 0.1)["edit"] == ""


def test_float_noise_is_not_a_changed_feature(diabetes_tree):
    """Solvers that round-trip through floats (OCEAN) return 1e-13 noise on untouched features."""
    import json
    from metrics import build_row
    t = diabetes_tree
    x = t.factuals.iloc[0][t.input_cols].values.astype(float)
    cf = x.copy()
    cf[1] += 10
    cf[2] += 1e-12 * t._range[2]
    row = build_row(t, "m", 0, x, cf, True, 0.1)
    assert row["sparsity"] == 1
    assert list(json.loads(row["edit"])) == [t.input_cols[1]]


def test_float_noise_is_not_an_actionability_violation(diabetes_tree):
    from metrics import build_row
    from plaus_metrics import declared_directions
    t = diabetes_tree
    j = declared_directions(t).index("inc")
    x = t.factuals.iloc[0][t.input_cols].values.astype(float)
    cf = x.copy()
    cf[j] -= 1e-12 * t._range[j]  # noise below the factual on an increase-only feature
    assert build_row(t, "m", 0, x, cf, True, 0.1)["act_violations"] == 0
