import pytest


@pytest.mark.parametrize("name", ["diabetes_tree", "german_tree", "compass_tree"])
def test_fixtures_load(name, request):
    task = request.getfixturevalue(name)
    assert len(task.factuals) == 5
    row = task.factuals.iloc[0][task.input_cols].values.astype(float)
    assert task.predict_row(row) == 0
