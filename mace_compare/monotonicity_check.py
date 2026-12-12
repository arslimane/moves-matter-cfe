"""Multi-boundary check: along the segment from the factual to RGCF's first flipping value on one
feature, how many times does the black-box label change? 1 = monotone in that direction; >1 means
a 9-quantile pool could skip over a closer boundary (the AAAI reviewer's monotonicity concern)."""
import argparse
import os

import numpy as np
import pandas as pd

DATASETS = ["adult", "credit", "compass", "bank", "diabetes", "german", "heloc"]


def boundary_crossings(task, factual, j, first_flip_value, n_points=200):
    x = np.array(factual, dtype=float)
    labels = []
    for v in np.linspace(x[j], first_flip_value, n_points):
        x[j] = v
        labels.append(task.predict_row(x))
    return int(np.count_nonzero(np.diff(labels)))


def first_flip(task, factual, j, n_grid=9):
    """Closest value in the 9-quantile pool of feature j that flips the label, or None."""
    from value_sources import value_pool
    y0 = task.predict_row(factual)
    vals = value_pool(task, j, factual, "quantile", n_grid)
    for v in sorted(vals, key=lambda v: abs(v - factual[j])):
        x = np.array(factual, dtype=float)
        x[j] = v
        if task.predict_row(x) != y0:
            return float(v)
    return None


def run(datasets, model, n_factuals, out):
    from compare import make_task
    from plaus_metrics import declared_directions
    rows = []
    for ds in datasets:
        task = make_task(ds, model, n_factuals)
        free = [j for j, d in enumerate(declared_directions(task)) if d != "fixed"]
        for sid in range(len(task.factuals)):
            f = task.factuals.iloc[sid][task.input_cols].values.astype(float)
            for j in free:
                v = first_flip(task, f, j)
                if v is not None:
                    rows.append(dict(dataset=ds, model=model, sample=sid, feature=task.input_cols[j],
                                     crossings=boundary_crossings(task, f, j, v)))
        print(f"{ds}: {sum(r['dataset'] == ds for r in rows)} (sample, feature) pairs")
    os.makedirs(out, exist_ok=True)
    df = pd.DataFrame(rows, columns=["dataset", "model", "sample", "feature", "crossings"])
    df.to_csv(os.path.join(out, "monotonicity.csv"), index=False)
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-d", "--datasets", nargs="+", default=DATASETS)
    ap.add_argument("-m", "--model", default="forest")
    ap.add_argument("-n", "--n_factuals", type=int, default=200)
    ap.add_argument("-o", "--out", default="_results_ijcai")
    a = ap.parse_args()
    df = run(a.datasets, a.model, a.n_factuals, a.out)
    print(df.groupby("dataset")["crossings"].agg(["mean", lambda s: (s > 1).mean()]))
