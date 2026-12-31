"""Exact single-feature optimum on tree ensembles, from the model's own thresholds, against RGCF-Search.
Per factual and feature j: probe the point of every threshold region of j (over the feature's whole range)
nearest to x_j; the nearest flipping probe is the single-feature optimum d1_j (normalized by j's range).
d1 = min_j d1_j. Joined with RGCF-Search's answers and the exact (MACE/OCEAN) reference of a merged result dir."""
import argparse
import json
import os

import numpy as np
import pandas as pd

from monotonicity_exact import DATASETS, thresholds


def nearest_probes(xj, lo, hi, th, is_int, xgb):
    """For each region between consecutive thresholds on [lo, hi], its point nearest to xj (None if empty)."""
    t = th[(th > lo) & (th < hi)]
    a, b = np.r_[lo, t], np.r_[t, hi]
    gap = 1e-9 * max(hi - lo, 1e-12)
    if xgb:  # [a, b): a point v is in the region iff a <= v < b
        top = np.ceil(b) - 1 if is_int else b - gap
        bot = np.ceil(a) if is_int else a
    else:  # sklearn (a, b]: a < v <= b
        top = np.floor(b) if is_int else b
        bot = np.floor(a) + 1 if is_int else a + gap
    bot[0] = np.ceil(lo) if is_int else lo  # the first region holds lo itself
    top[-1] = np.floor(hi) if is_int else hi
    ok = bot <= top
    return np.clip(xj, bot[ok], top[ok])


def run(results, datasets, models, n_factuals, out):
    from compare import make_task
    rows = []
    for mc in models:
        for ds in datasets:
            task = make_task(ds, mc, n_factuals)
            cols = task.input_cols
            th = [thresholds(task, j) for j in range(len(cols))]
            lo = np.array([task.lower[c] for c in cols], float)
            hi = np.array([task.upper[c] for c in cols], float)
            for sid in range(len(task.factuals)):
                f = task.round_ints(task.factuals.iloc[sid][cols].values.astype(float))
                y0 = task.predict_row(f)
                best, bestj = np.inf, None
                for j in range(len(cols)):
                    p = nearest_probes(f[j], min(lo[j], f[j]), max(hi[j], f[j]), th[j], cols[j] in task.int_cols,
                                       task.model_class == "xgb")
                    p = p[p != f[j]]
                    if not len(p):
                        continue
                    X = np.repeat(f[None], len(p), 0); X[:, j] = p
                    fl = p[task.black_box.predict(X) != y0]
                    if len(fl):
                        d = np.abs(fl - f[j]).min() / task._range[j]
                        if d < best:
                            best, bestj = d, cols[j]
                rows.append(dict(dataset=ds, model=mc, sample=sid, d1=best if bestj else np.nan, d1_feature=bestj))
            print(mc, ds, flush=True)
    g = pd.DataFrame(rows)
    r = pd.read_csv(os.path.join(results, "compare_per_sample.csv"), keep_default_na=False, na_values=[""],
                    usecols=["dataset", "model", "method", "seed", "sample", "found", "distance", "sparsity", "edit", "status"])
    r = r[r["model"].isin(models) & r["dataset"].isin(datasets)]
    ex = r[r["method"].isin(["mace", "ocean"]) & (r["found"].astype(str).isin(["1", "True", "1.0"]))
           & (r["status"] != "incumbent")].groupby(["dataset", "model", "sample"])["distance"].min().rename("d_exact")
    s = r[(r["method"] == "our") & (r["seed"] == r["seed"].min())].set_index(["dataset", "model", "sample"])
    g = g.join(s[["found", "distance", "sparsity", "edit"]], on=["dataset", "model", "sample"]).join(ex, on=["dataset", "model", "sample"])

    def one_edit(e):
        try:
            v = list(json.loads(e).values())
        except (TypeError, ValueError):
            return np.nan
        return v[0] if len(v) == 1 else np.nan
    g["search_edit"] = g["edit"].map(one_edit)  # |cf_j - x_j| / range_j of a single-feature answer
    g["scale"] = g["distance"] / g["search_edit"]  # distance units per normalized edit (constant per task)
    g["scale"] = g.groupby(["dataset", "model"])["scale"].transform("median")
    g["d1_dist"] = g["d1"] * g["scale"]
    os.makedirs(out, exist_ok=True)
    g.drop(columns=["edit"]).to_csv(os.path.join(out, "optimality_gap.csv"), index=False)
    return g


def summary(g, eps=1e-3):
    one = g[g["search_edit"].notna() & g["d1"].notna()]
    ratio = one["search_edit"] / one["d1"]
    both = g[g["d_exact"].notna() & g["d1_dist"].notna()]
    return dict(n_single=len(one), within1=float((ratio <= 1.01).mean() * 100), med_ratio=float(ratio.median()),
                mean_gap=float((one["distance"] - one["d1_dist"]).mean()),
                n_exact=len(both), multi_better=float((both["d_exact"] < both["d1_dist"] - eps).mean() * 100),
                exact_gain=float((both["d1_dist"] - both["d_exact"]).clip(lower=0).mean()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, help="merged result dir with compare_per_sample.csv")
    ap.add_argument("-d", "--datasets", nargs="+", default=DATASETS)
    ap.add_argument("-m", "--models", nargs="+", default=["tree", "forest", "rf100", "xgb"])
    ap.add_argument("-n", "--n_factuals", type=int, default=100)
    ap.add_argument("-o", "--out", default="_results_ijcai")
    a = ap.parse_args()
    g = run(a.results, a.datasets, a.models, a.n_factuals, a.out)
    print(summary(g))
    for m, gm in g.groupby("model"):
        print(m, summary(gm))
