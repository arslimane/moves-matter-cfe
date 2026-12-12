import numpy as np
from sklearn.tree import DecisionTreeClassifier

from query_count import CountingModel


def test_counts_rows_in_batches():
    X = np.random.default_rng(0).random((20, 3))
    m = CountingModel(DecisionTreeClassifier(random_state=0).fit(X, X[:, 0] > 0.5))
    m.predict_proba(X[:7])
    assert m.rows == 7
    m.predict(X[:2])
    assert m.rows == 9
    m.reset()
    assert m.rows == 0
    assert list(m.classes_) == [False, True]


def test_predict_row_counts_one(diabetes_tree):
    task = diabetes_tree
    task.black_box.reset()
    task.predict_row(task.factuals.iloc[0][task.input_cols].values.astype(float))
    assert task.black_box.rows == 1


def test_our_method_reports_queries(diabetes_tree):
    from compare import evaluate
    from our_method import RGCF
    rows = evaluate(diabetes_tree, "our", RGCF(diabetes_tree).generate)
    assert len(rows) == 5
    assert all(r["queries"] > 0 for r in rows)
    assert all(r["seed"] == 0 and "cf" in r and "train_queries" in r for r in rows)
