"""Two-feature observed-value scan after RGCF-Search (black-box, query-counted).
Per factual: every pair (i, j) of observed values whose normalized L1 cost is below Search's answer, visited
cheapest-first until the first label flip, then each coordinate bisected toward the factual. Tells how much of
the multi-feature gap to the exact solvers the same moves close, and at what query cost."""
import argparse
import itertools
import os

import numpy as np
import pandas as pd

from monotonicity_exact import DATASETS


def bisect(task, f, cf, y0, steps=14):
    """Pull each changed coordinate toward the factual while the label stays flipped."""
    cf, q = cf.copy(), 0
    for j in np.flatnonzero(cf != f):
        lo, hi = f[j], cf[j]  # lo keeps y0, hi flips
        for _ in range(steps):
            mid = (lo + hi) / 2
            if mid in (lo, hi):
                break
            t = cf.copy(); t[j] = mid; t = task.round_ints(t); q += 1
            if t[j] != hi and task.predict_row(t) != y0:
                hi = t[j]
            else:
                lo = mid
        cf[j] = hi
    return cf, q


def pair_scan(task, f, y0, bound, pools, batch=4096):
    """Cheapest flipping pair with cost < bound (normalized L1); returns (cost or nan, queries)."""
    r = task._range
    cand = []
    for i, j in itertools.combinations(range(len(f)), 2):
        ci, cj = np.abs(pools[i] - f[i]) / r[i], np.abs(pools[j] - f[j]) / r[j]
        vi, vj = pools[i][(ci > 0) & (ci < bound)], pools[j][(cj > 0) & (cj < bound)]
        if not len(vi) or not len(vj):
            continue
        A, B = np.meshgrid(vi, vj, indexing="ij")
        c = (np.abs(A - f[i]) / r[i] + np.abs(B - f[j]) / r[j]).ravel()
        k = c < bound
        if k.any():
            cand.append(np.c_[np.full(k.sum(), i), np.full(k.sum(), j), A.ravel()[k], B.ravel()[k], c[k]])
    if not cand:
        return np.nan, 0
    C = np.vstack(cand)
    C = C[np.argsort(C[:, 4], kind="stable")]
    q = 0
    for s in range(0, len(C), batch):
        b = C[s:s + batch]
        X = np.repeat(f[None], len(b), 0)
        X[np.arange(len(b)), b[:, 0].astype(int)] = b[:, 2]
        X[np.arange(len(b)), b[:, 1].astype(int)] = b[:, 3]
        hit = np.flatnonzero(task.black_box.predict(X) != y0)
        if len(hit):
            q += hit[0] + 1
            cf, qb = bisect(task, f, X[hit[0]], y0)
            return float((np.abs(cf - f) / r).sum()), q + qb
        q += len(b)
    return np.nan, q


def run(gap_csv, datasets, models, n_factuals, out):
    from compare import make_task
    g = pd.read_csv(gap_csv)
    rows = []
    for mc in models:
        for ds in datasets:
            gt = g[(g.dataset == ds) & (g.model == mc)].set_index("sample")
            if gt.empty:
                continue
            task = make_task(ds, mc, n_factuals)
            cols = task.input_cols
            pools = [np.unique(task.train_frame[c].values.astype(float)) for c in cols]
            for sid in range(len(task.factuals)):
                if sid not in gt.index or not gt.at[sid, "found"]:
                    continue
                f = task.round_ints(task.factuals.iloc[sid][cols].values.astype(float))
                bound = gt.at[sid, "distance"] / gt.at[sid, "scale"]  # Search's answer, normalized L1
                c2, q = pair_scan(task, f, task.predict_row(f), bound, pools)
                rows.append(dict(dataset=ds, model=mc, sample=sid, pair_cost=c2, pair_queries=q))
            print(mc, ds, flush=True)
    p = pd.DataFrame(rows).merge(g, on=["dataset", "model", "sample"])
    p["pair_dist"] = p["pair_cost"] * p["scale"]
    p["best_dist"] = p[["distance", "pair_dist"]].min(axis=1)
    p.to_csv(out, index=False)
    return p


def summary(p, eps=1e-3):
    e = p[p["d_exact"].notna()]
    gap = (e["distance"] - e["d_exact"]).clip(lower=0)
    gap2 = (e["best_dist"] - e["d_exact"]).clip(lower=0)
    multi = e["d_exact"] < e["d1_dist"] - eps
    return dict(n=len(e), n_multi=int(multi.sum()), improved=float(p["pair_dist"].notna().mean() * 100),
                closed=float((1 - gap2.sum() / gap.sum()) * 100),
                multi_matched=float((e["best_dist"][multi] <= e["d_exact"][multi] + eps).mean() * 100),
                within_eps_before=float((e["distance"] <= e["d_exact"] + eps).mean() * 100),
                within_eps_after=float((e["best_dist"] <= e["d_exact"] + eps).mean() * 100),
                q_median=float(p["pair_queries"].median()), q_mean=float(p["pair_queries"].mean()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gap", default="_results_ijcai/optimality_gap.csv")
    ap.add_argument("-d", "--datasets", nargs="+", default=DATASETS)
    ap.add_argument("-m", "--models", nargs="+", default=["tree", "forest", "rf100", "xgb"])
    ap.add_argument("-n", "--n_factuals", type=int, default=100)
    ap.add_argument("-o", "--out", default="_results_ijcai/pair_scan.csv")
    a = ap.parse_args()
    p = run(a.gap, a.datasets, a.models, a.n_factuals, a.out)
    print(summary(p))
    for m, pm in p.groupby("model"):
        print(m, summary(pm))
