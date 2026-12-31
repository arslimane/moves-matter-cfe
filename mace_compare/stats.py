"""Statistics on the per-sample results frame (one row per dataset/model/method/seed/sample)."""
import math

import numpy as np
import pandas as pd
from scipy import stats as ss

CELL = ["dataset", "model", "sample"]
EXACT = {"mace", "ocean"}


def seed_mean(df):
    """Average seeds per (dataset, model, method, sample): found -> fraction of seeds that found a CF,
    numeric metrics -> mean over the seeds that found one (NaN rows are skipped)."""
    return df.groupby(["dataset", "model", "method", "sample"], as_index=False).mean(numeric_only=True)


def common_solved(df, methods):
    """Rows of `methods` restricted to samples every one of them solved (on every seed)."""
    d = seed_mean(df[df["method"].isin(methods)])
    ok = d[d["found"] >= 1].groupby(CELL)["method"].nunique()
    keep = ok[ok == len(set(methods))].index
    return d.set_index(CELL).loc[lambda x: x.index.isin(keep)].reset_index()


def exact_distance(df):
    """Per row: best found distance of MACE or OCEAN on the same sample; NaN otherwise."""
    base = df["method"].astype(str).str.split("@").str[0]
    ex = df[base.isin(EXACT) & df["found"].astype(bool) & ~df.get("status", pd.Series("", index=df.index)).eq("incumbent")]  # proven answers only
    return df.join(ex.groupby(CELL)["distance"].min().rename("d_exact"), on=CELL)["d_exact"]


def regret(df):
    """distance / d_exact, d_exact = best found distance of MACE or OCEAN on the same sample; NaN otherwise."""
    return (df["distance"].where(df["found"].astype(bool)) / exact_distance(df)).rename("regret")


def additive_regret(df):
    """distance - d_exact: finite even when the exact optimum is ~0 (factual on the decision boundary)."""
    return (df["distance"].where(df["found"].astype(bool)) - exact_distance(df)).rename("add_regret")


def break_even(train_s, gen_s, base_gen_s):
    """Explanations after which training pays off against a baseline taking base_gen_s per explanation
    (rounded up: the first whole explanation count at which it has paid off)."""
    gap = base_gen_s - gen_s
    return math.ceil(train_s / gap) if gap > 0 else math.inf


def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


def wilcoxon_holm(df, pairs, metric="distance"):
    """Paired Wilcoxon signed-rank per (a, b) on samples both solved (seed-averaged), Holm-adjusted."""
    d = seed_mean(df)
    rows = []
    for a, b in pairs:
        x = d[d["method"] == a].set_index(CELL)[metric]
        y = d[d["method"] == b].set_index(CELL)[metric]
        xy = pd.concat([x, y], axis=1, keys=["a", "b"], join="inner").dropna()
        diff = xy["a"] - xy["b"]
        if len(xy) == 0 or np.allclose(diff, 0):
            stat, p = np.nan, 1.0
        else:
            stat, p = ss.wilcoxon(xy["a"], xy["b"])
        rows.append(dict(a=a, b=b, n=len(xy), stat=stat, p=p, median_diff=float(diff.median()) if len(xy) else np.nan))
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out["p"].values) if len(out) else []
    return out


def nemenyi_cd(k, n, alpha=0.05):
    q = ss.studentized_range.ppf(1 - alpha, k, np.inf) / math.sqrt(2)
    return q * math.sqrt(k * (k + 1) / (6.0 * n))


def friedman_nemenyi(df, methods, metric):
    """Demsar (2006): blocks = (dataset, model) configurations, value = mean `metric` over the samples all
    `methods` solved; lower is better. Returns (average ranks, Nemenyi CD at 0.05, Friedman p)."""
    d = common_solved(df, methods)
    table = d.groupby(["dataset", "model", "method"])[metric].mean().unstack("method")[list(methods)].dropna()
    ranks = table.rank(axis=1, method="average")
    p = ss.friedmanchisquare(*[table[m] for m in methods]).pvalue if len(table) > 1 else np.nan
    return ranks.mean().to_dict(), nemenyi_cd(len(methods), len(table)), p
