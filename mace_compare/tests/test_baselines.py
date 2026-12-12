def _check(task, rows, min_cov):
    assert len(rows) == len(task.factuals)
    assert sum(r["found"] for r in rows) / len(rows) >= min_cov
    cols = task.input_cols
    for sid, r in enumerate(rows):
        if r["found"]:
            import json
            import numpy as np
            f = task.factuals.iloc[sid][cols].values.astype(float)
            assert task.predict_row(np.array(json.loads(r["cf"]))) != task.predict_row(f)


def test_nice_runs(diabetes_tree):
    from methods_extra import run_nice
    rows = run_nice(diabetes_tree)
    _check(diabetes_tree, rows, 0.8)
    assert all(r["method"] == "nice" and r["queries"] > 0 for r in rows)


def test_dice_genetic_runs(diabetes_tree):
    from methods_extra import run_dice
    rows = run_dice(diabetes_tree, method="genetic")
    _check(diabetes_tree, rows, 0.6)
    assert all(r["method"] == "dice_genetic" for r in rows)
