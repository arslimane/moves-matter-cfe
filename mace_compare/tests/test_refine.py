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


def test_refine_never_bisects_nominal_codes(german_tree, monkeypatch):
    import numpy as np
    from our_method import RGCF
    t = german_tree
    r = RGCF(t)
    cols = list(t.input_cols)
    nom = [j for j, c in enumerate(cols) if c in t.nominal_cols]
    num = [j for j, c in enumerate(cols) if c not in t.nominal_cols and t._range[j] > 4]
    assert nom and num
    x = t.factuals.iloc[0][cols].values.astype(float)
    j = next(j for j in nom if len(np.unique(t.train_frame[cols[j]])) >= 3)
    levels = np.unique(t.train_frame[cols[j]].values.astype(float))
    cf = x.copy()
    cf[j] = levels[-1] if x[j] != levels[-1] else levels[0]
    cf[num[0]] = x[num[0]] + t._range[num[0]] / 2
    monkeypatch.setattr(t, "predict_row", lambda z: 1)  # every candidate "flips"
    out = r._refine(x, cf, 1)
    assert out[j] == cf[j]                                # nominal edit kept whole
    assert abs(out[num[0]] - x[num[0]]) < abs(cf[num[0]] - x[num[0]])  # numeric edit shrunk


def test_flip_value_checks_both_sides(diabetes_tree, monkeypatch):
    """Proposition: nearest-first scan + bisection returns the nearest single-feature flip, even when
    the nearer boundary's representative value lies farther away than the other side's."""
    import numpy as np
    from our_method import RGCF
    t = diabetes_tree
    r = RGCF(t)
    j = 0
    r.values[j] = np.array([-1.0, -0.5, 0.0, 0.3, 1.0])
    r.direction[j], r.nominal[j] = "any", False
    x = np.zeros(len(t.input_cols))
    monkeypatch.setattr(t, "round_ints", lambda z: np.asarray(z, dtype=float))
    monkeypatch.setattr(t, "predict_row", lambda z: int(z[0] <= -0.1 or z[0] >= 0.25))
    v = r._flip_value(x, j, 1)
    assert abs(v - (-0.1)) < 1e-3
