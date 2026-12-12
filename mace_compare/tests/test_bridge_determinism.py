import numpy as np


def test_mace_tree_ignores_global_rng():
    """Exact solvers run in a worker that rebuilds the task: its tree must be the main process's."""
    from bridge import MaceTask, loadModel
    np.random.seed(123)
    a = MaceTask("credit", "tree", n_factuals=2).sklearn_model.tree_
    loadModel.loadModelForDataset.memo.clear()  # a fresh process has no memo
    np.random.seed(456)
    b = MaceTask("credit", "tree", n_factuals=2).sklearn_model.tree_
    assert a.node_count == b.node_count
    assert np.array_equal(a.feature, b.feature) and np.array_equal(a.threshold, b.threshold)
