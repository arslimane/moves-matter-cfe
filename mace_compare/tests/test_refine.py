import numpy as np

from our_method import RGCF


def _perturbed_cfs(task):
    """(factual, cf, target) where cf has one extra, unnecessary edit added."""
    rg = RGCF(task)
    out = []
    for sid in range(len(task.factuals)):
        f = task.round_ints(task.factuals.iloc[sid][task.input_cols].values.astype(float))
        target = 1 - task.predict_row(f)
        cf, found, _ = rg.generate(f)
        if not found:
            continue
        for j in range(len(f)):
            if cf[j] == f[j]:
                cand = cf.copy()
                cand[j] = rg.values[j].max()
                cand = task.round_ints(cand)
                if task.predict_row(cand) == target:
                    cf = cand
                    break
        out.append((f, cf, target))
    return rg, out


def test_refine_keeps_validity(german_tree):
    rg, cases = _perturbed_cfs(german_tree)
    assert cases
    for f, cf, target in cases:
        assert german_tree.predict_row(rg.refine_cf(f, cf, target)) == target


def test_refine_never_increases_distance(german_tree):
    rg, cases = _perturbed_cfs(german_tree)
    for f, cf, target in cases:
        r = rg.refine_cf(f, cf, target)
        assert german_tree.mace_distance(f, r) <= german_tree.mace_distance(f, cf) + 1e-12


def test_rgcfrl_emits_raw_and_r(diabetes_tree):
    from methods_rl import run_rgcfrl
    rows = run_rgcfrl(diabetes_tree, algo="ppo", total_timesteps=500, seed=0)
    raw = [r for r in rows if r["method"] == "rgcfrl_ppo"]
    ref = [r for r in rows if r["method"] == "rgcfrl_ppo_r"]
    assert len(raw) == len(ref) == len(diabetes_tree.factuals)
    assert {r["train_time"] for r in raw} == {r["train_time"] for r in ref}
    assert all("found_rollout" in r for r in rows) and all("refine_moved" in r for r in ref)
    for a, b in zip(raw, ref):
        assert b["queries"] >= a["queries"] and b["time"] >= a["time"]
        if a["found"]:
            assert b["distance"] <= a["distance"] + 1e-12
