import numpy as np
import pytest

from value_sources import SOURCES, value_pool

GRID = ["uniform", "quantile", "all", "increment", "hybrid", "uniform_full", "increment_reach"]


def _f(task, sid=0):
    return task.round_ints(task.factuals.iloc[sid][task.input_cols].values.astype(float))


@pytest.mark.parametrize("source", GRID)
def test_pools_respect_direction(german_tree, source):
    f = _f(german_tree)
    for j in range(len(f)):
        pool = value_pool(german_tree, j, f, source, direction="inc")
        assert np.all(pool >= f[j]) and not np.any(pool == f[j])


def test_quantile_pool_subset_of_all(german_tree):
    f = _f(german_tree)
    for j in range(len(f)):
        assert set(value_pool(german_tree, j, f, "quantile")) <= set(value_pool(german_tree, j, f, "all"))


def test_observed_pools_come_from_training_split(german_tree):
    f = _f(german_tree)
    for j, c in enumerate(german_tree.input_cols):
        assert set(value_pool(german_tree, j, f, "all")) <= set(german_tree.train_frame[c].astype(float))


def test_sources_listed():
    assert set(GRID) == set(SOURCES)


@pytest.mark.parametrize("source", GRID)
def test_exhaustive_single_edit_is_valid_and_sparse(german_tree, source):
    from search_grid import exhaustive_single_edit
    for sid in range(3):
        f = _f(german_tree, sid)
        cf, found, _ = exhaustive_single_edit(german_tree, f, source)
        if found:
            assert german_tree.predict_row(cf) != german_tree.predict_row(f)
            assert int(np.sum(cf != f)) == 1


def test_random_search_respects_budget(german_tree):
    from search_grid import random_search
    f = _f(german_tree)
    german_tree.black_box.reset()
    random_search(german_tree, f, "quantile", budget=40, seed=0)
    assert german_tree.black_box.rows <= 41


def test_greedy_runs(german_tree):
    from search_grid import greedy
    cf, found, _ = greedy(german_tree, _f(german_tree), "uniform")
    assert found in (True, False)


def test_env_relative_actions(german_tree):
    from rgcf_env import RGCFEnv
    env = RGCFEnv(german_tree, value_source="increment")
    assert any(env.action_rel)
    a = env.action_rel.index(True)
    env.current_instance_idx = 0
    env.reset()
    j, v = env.action_value(a, env.modified_features)
    before = env.modified_features.copy()
    env.step(a)
    assert np.isclose(env.modified_features[j], german_tree.round_ints(np.where(np.arange(len(before)) == j, v, before))[j])


def test_rgcf_weights_env(diabetes_tree, monkeypatch):
    from our_method import RGCF
    monkeypatch.setenv("RGCF_WEIGHTS", "1.0,0.6,0.1,0.4")
    r = RGCF(diabetes_tree)
    assert (r.w_valid, r.w_prox, r.w_spars, r.w_plaus) == (1.0, 0.6, 0.1, 0.4)
    monkeypatch.delenv("RGCF_WEIGHTS")
    assert RGCF(diabetes_tree).w_prox == 0.30
