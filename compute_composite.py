import os
from glob import glob

import numpy as np
import pandas as pd

# coverage is higher-better; distance/sparsity/implausibility are lower-better
HIGHER_BETTER = (True, False, False, False)
METRIC_COLS = ("coverage", "distance", "sparsity", "implausibility")

# Per-method results: each runner writes a `data/<name>_results.csv` with the
# columns above plus `dataset`. Add a method here once its sweep file exists.
METHOD_FILES = {
    "PPO-Standard":   "data/ppo_standard_results.csv",
    "PPO-Custom":     "data/ppo_custom_results.csv",
    "A2C":            "data/a2c_results.csv",
    "DQN":            "data/dqn_results.csv",
    "Double-DQN":     "data/double_dqn_results.csv",
    "GRPO":           "data/grpo_results.csv",
    "MACE":           "data/mace_results.csv",
    "CERTIFAI":       "data/certifai_results.csv",
    "DiCE":           "data/dice_results.csv",
}

# Datasets in the order we want them in the table
DATASETS = ("breast_cancer", "diabetes", "adult", "bank")


def _norm(values, higher_better):
    # min-max normalise one metric to [0,1] (best=1); constant metric -> 1
    v = np.asarray(values, dtype=float)
    vmin, vmax = v.min(), v.max()
    if vmax == vmin:
        return np.ones_like(v)
    return (v - vmin) / (vmax - vmin) if higher_better else (vmax - v) / (vmax - vmin)


def _load_method_metrics():
    # build {method: {dataset: (cov, dist, spars, impl)}} from existing CSVs
    out = {}
    for method, path in METHOD_FILES.items():
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path)
        if "dataset" not in df.columns:
            continue
        per_ds = {}
        for _, row in df.iterrows():
            ds = row["dataset"]
            if any(c not in row or pd.isna(row[c]) for c in METRIC_COLS):
                continue
            per_ds[ds] = tuple(float(row[c]) for c in METRIC_COLS)
        if per_ds:
            out[method] = per_ds
    return out


def composite_for_dataset(per_method_metrics):
    # mean of the four normalised metrics, per method, on a single dataset
    methods = list(per_method_metrics.keys())
    mat = np.array([per_method_metrics[m] for m in methods], dtype=float)
    normed = np.column_stack([_norm(mat[:, j], HIGHER_BETTER[j]) for j in range(4)])
    return dict(zip(methods, normed.mean(axis=1)))


def build_table(method_metrics, datasets):
    # composite scores for each dataset -> DataFrame (methods x datasets)
    rows = {}
    for ds in datasets:
        per_method = {m: vals[ds] for m, vals in method_metrics.items() if ds in vals}
        if per_method:
            rows[ds] = composite_for_dataset(per_method)
    df = pd.DataFrame(rows)
    return df


def with_ranks(df):
    # format each cell as "score (rank)" and return the rank table too
    ranks = df.rank(ascending=False, method="min").astype(int)
    out = df.copy()
    for ds in df.columns:
        out[ds] = [f"{df.loc[m, ds]:.4f} ({ranks.loc[m, ds]})" for m in df.index]
    return out, ranks


def main():
    method_metrics = _load_method_metrics()
    if not method_metrics:
        print("No per-method results found in data/<method>_results.csv. "
              "Run the methods first (e.g. python run_full_sweep.py).")
        return
    print(f"Loaded results for: {sorted(method_metrics)}")
    df = build_table(method_metrics, DATASETS)
    disp, ranks = with_ranks(df)
    print("\n=== composite scores ===")
    print(disp.to_string())

    print("\n=== per-dataset summary ===")
    for ds in df.columns:
        col = df[ds].dropna()
        best, med = col.idxmax(), col.median()
        print(f"\n{ds}: best = {best} ({col[best]:.4f}); median = {med:.4f}")
        for m in ("PPO-Custom", "PPO-Standard", "MACE", "A2C", "DQN", "Double-DQN"):
            if m in col.index:
                imp_med = (col[m] - med) / med * 100 if med else float("nan")
                print(f"   {m}: {col[m]:.4f} (rank {int(ranks.loc[m, ds])}), "
                      f"{imp_med:+.1f}% vs median")

    os.makedirs("data", exist_ok=True)
    df.round(4).to_csv("data/composite_scores.csv")
    print("\nSaved -> data/composite_scores.csv")


if __name__ == "__main__":
    main()
