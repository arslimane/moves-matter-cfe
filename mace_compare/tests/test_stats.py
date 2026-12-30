import math

import numpy as np
import pandas as pd


def test_break_even():
    from stats import break_even
    assert break_even(80, 0.1, 13.3) == 7  # 6.06 rounded up
    assert break_even(80, 1.0, 0.5) == math.inf


def test_regret_nan_without_exact():
    from stats import regret
    df = pd.DataFrame(dict(
        dataset="d", model="m", seed=0,
        method=["our", "mace", "our", "mace", "ocean"],
        sample=[0, 0, 1, 1, 1],
        found=[True, True, True, False, True],
        distance=[0.2, 0.1, 0.3, np.nan, 0.15]))
    r = regret(df)
    assert r.iloc[0] == 2.0 and r.iloc[1] == 1.0
    assert r.iloc[2] == 2.0  # MACE failed on sample 1, OCEAN solved it
    df.loc[4, "found"] = False
    assert np.isnan(regret(df).iloc[2])


def test_holm_monotone():
    from stats import wilcoxon_holm
    rng = np.random.default_rng(0)
    base = rng.random(30)
    rows = []
    for m, shift in [("a", 0.0), ("b", 0.05), ("c", 0.3), ("d", 0.01)]:
        for s, v in enumerate(base + shift + rng.normal(0, 0.02, 30)):
            rows.append(dict(dataset="d", model="m", method=m, seed=0, sample=s, found=True, distance=v))
    out = wilcoxon_holm(pd.DataFrame(rows), [("a", "b"), ("a", "c"), ("a", "d")])
    out = out.sort_values("p")
    assert (np.diff(out["p_holm"].values) >= -1e-12).all()
    assert (out["p_holm"] >= out["p"]).all()


def test_cd_value():
    from stats import nemenyi_cd
    assert abs(nemenyi_cd(4, 12) - 1.354) < 0.01


def test_query_cd_excludes_methods_without_query_counts():
    from make_paper_assets import cd_methods
    df = pd.DataFrame(dict(method=["mace", "our", "nice", "ocean"], queries=[np.nan, 5, 3, np.nan]))
    assert "mace" not in cd_methods(df, "queries") and "ocean" not in cd_methods(df, "queries")
    assert "mace" in cd_methods(df, "distance")


def test_additive_regret_finite_at_zero_optimum():
    from stats import additive_regret
    df = pd.DataFrame({"dataset": ["a"] * 3, "model": ["m"] * 3, "sample": [0] * 3,
                       "method": ["ocean", "our", "nice"], "found": [1, 1, 0], "distance": [0.0, 0.02, 0.5]})
    r = additive_regret(df)
    assert r.iloc[1] == 0.02 and np.isnan(r.iloc[2])
