import numpy as np
import pytest

from models import MODEL_CLASSES, build_model, parse_rf


@pytest.mark.parametrize("mc", sorted(MODEL_CLASSES - {"tree"}) + ["rf:20:4"])
def test_build_each_model_class(mc):
    from generic_task import GenericTask
    task = GenericTask("diabetes", mc, n_factuals=3)
    X = task.factuals[task.input_cols].values.astype(float)
    assert set(np.unique(task.black_box.predict(X))) <= {0, 1}
    assert len(task.factuals) == 3


def test_rf_param_parse():
    assert parse_rf("rf:50:4") == (50, 4)
    assert parse_rf("rf:200:none") == (200, None)
    assert parse_rf("forest") is None


def test_mace_ok_flags():
    from generic_task import GenericTask
    assert GenericTask("diabetes", "forest", n_factuals=1).mace_ok
    assert not GenericTask("diabetes", "xgb", n_factuals=1).mace_ok


def test_mace_skips_unencodable_model():
    from compare import run_mace
    from generic_task import GenericTask
    rows = run_mace(GenericTask("diabetes", "xgb", n_factuals=2))
    assert len(rows) == 2 and all(r["found"] == 0 for r in rows)
    assert all(r["status"] == "unsupported" for r in rows)


def test_heloc_loads():
    from generic_task import GenericTask
    task = GenericTask("heloc", "tree", n_factuals=3)
    assert len(task.input_cols) == 22 and len(task.factuals) == 3
    assert (task.data_frame[task.input_cols] > -9).all().all()  # no-record rows dropped
