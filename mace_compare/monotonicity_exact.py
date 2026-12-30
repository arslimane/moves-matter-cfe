"""Exact check of Proposition 1's hypothesis on the full observed pool, from the model's own thresholds.
Per (factual, free feature): scan all observed values nearest-first to the first flipping one, v*; then on the
segment [x_j, v*] count label changes exactly (one probe per threshold interval) and test the interval
condition (every interval between consecutive thresholds on the segment holds an observed value)."""
import argparse
import os

import numpy as np
import pandas as pd

DATASETS = ["adult", "credit", "compass", "bank", "diabetes", "german", "heloc"]


def thresholds(task, j):
    m = task.sklearn_model
    if task.model_class == "xgb":
        b = m.get_booster()
        names = b.feature_names or [f"f{k}" for k in range(len(task.input_cols))]
        df = b.trees_to_dataframe()
        return np.unique(df.loc[df["Feature"] == names[j], "Split"].astype(float).values)
    trees = getattr(m, "estimators_", [m])
    return np.unique(np.concatenate([e.tree_.threshold[e.tree_.feature == j] for e in trees]))


def segment(task, f, j, obs, th):
    """(crossings, interval condition) on [x_j, v*], or None when no observed value flips the label."""
    xj = f[j]
    cand = obs[obs != xj]
    if not len(cand):
        return None
    cand = cand[np.argsort(np.abs(cand - xj), kind="stable")]
    X = np.repeat(f[None], len(cand), 0); X[:, j] = cand
    y0 = task.predict_row(f)
    flip = np.nonzero(task.black_box.predict(X) != y0)[0]
    if not len(flip):
        return None
    v = cand[flip[0]]
    lo, hi = min(xj, v), max(xj, v)
    t = th[(th > lo) & (th < hi)]
    edges = np.r_[lo, t, hi]
    is_int = task.input_cols[j] in task.int_cols
    if is_int:  # one integer per region that holds one (sklearn (a, b]: floor(b); XGBoost [a, b): ceil(a))
        a, b = edges[:-1], edges[1:]
        p = np.ceil(a) if task.model_class == "xgb" else np.floor(b)
        mid = p[(p >= a) & (p <= b)]
    else:
        mid = (edges[:-1] + edges[1:]) / 2
    probes = np.unique(np.r_[lo, mid, hi])
    if v < xj:
        probes = probes[::-1]
    P = np.repeat(f[None], len(probes), 0); P[:, j] = probes
    lab = task.black_box.predict(P)
    inner = [(a, b) for a, b in zip(t[:-1], t[1:])]  # intervals strictly inside the segment
    if task.model_class == "xgb":  # v < t goes left: regions are [t_i, t_i+1)
        cond = all(((obs >= a) & (obs < b)).any() for a, b in inner if not is_int or np.ceil(a) < b)
    else:  # sklearn, v <= t goes left: regions are (t_i, t_i+1]; on integer features skip regions with no integer
        cond = all(((obs > a) & (obs <= b)).any() for a, b in inner if not is_int or np.floor(b) > a)
    return int(np.count_nonzero(np.diff(lab))), bool(cond)


def run(datasets, models, n_factuals, out):
    from compare import make_task
    from plaus_metrics import declared_directions
    rows = []
    for mc in models:
        for ds in datasets:
            task = make_task(ds, mc, n_factuals)
            free = [j for j, d in enumerate(declared_directions(task)) if d != "fixed"]
            obs = {j: np.unique(task.train_frame[task.input_cols[j]].values.astype(float)) for j in free}
            th = {j: thresholds(task, j) for j in free}
            for sid in range(len(task.factuals)):
                f = task.round_ints(task.factuals.iloc[sid][task.input_cols].values.astype(float))
                for j in free:
                    r = segment(task, f, j, obs[j], th[j])
                    if r is not None:
                        rows.append(dict(dataset=ds, model=mc, sample=sid, feature=task.input_cols[j],
                                         crossings=r[0], cond=r[1]))
            print(mc, ds, sum((r["dataset"] == ds) & (r["model"] == mc) for r in rows), flush=True)
    os.makedirs(out, exist_ok=True)
    df = pd.DataFrame(rows, columns=["dataset", "model", "sample", "feature", "crossings", "cond"])
    df.to_csv(os.path.join(out, "monotonicity_exact.csv"), index=False)
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-d", "--datasets", nargs="+", default=DATASETS)
    ap.add_argument("-m", "--models", nargs="+", default=["forest", "rf100", "xgb"])
    ap.add_argument("-n", "--n_factuals", type=int, default=100)
    ap.add_argument("-o", "--out", default="_results_ijcai")
    a = ap.parse_args()
    df = run(a.datasets, a.models, a.n_factuals, a.out)
    print(df.groupby("model").agg(pairs=("crossings", "size"), multi=("crossings", lambda s: (s > 1).mean()),
                                  cond=("cond", "mean")))
