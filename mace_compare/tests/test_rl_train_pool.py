"""RL policies must train only on training-split rows (test factuals are explained, never trained on)."""
import numpy as np


def _train_keys(task):
    return {np.asarray(r, dtype=float).tobytes() for r in task.train_frame[task.input_cols].values}


def test_generic_env_samples_training_rows_only(diabetes_tree):
    from methods_rl import _make_env, _restrict_to_train
    env = _make_env(diabetes_tree)
    _restrict_to_train(env, diabetes_tree, seed=0)
    keys = _train_keys(diabetes_tree)
    for _ in range(150):
        env.reset()
        assert np.asarray(env.original_features, dtype=float).tobytes() in keys


def test_rgcf_env_samples_training_rows_only(diabetes_tree):
    from methods_rl import _make_rgcf_env
    env = _make_rgcf_env(diabetes_tree)
    keys = _train_keys(diabetes_tree)
    env.set_pool(np.arange(len(env._data)))  # curriculum phase "all rows"
    for _ in range(150):
        env.reset()
        assert np.asarray(env.original_features, dtype=float).tobytes() in keys


def test_generation_still_reaches_test_factuals(diabetes_tree):
    from methods_rl import _make_rgcf_env, _find_row
    env = _make_rgcf_env(diabetes_tree)
    f = diabetes_tree.factuals.iloc[0][diabetes_tree.input_cols].values.astype(float)
    env.use_random_sampling = False
    env.current_instance_idx = _find_row(env, f)
    env.reset()
    assert np.allclose(env.original_features, f)
