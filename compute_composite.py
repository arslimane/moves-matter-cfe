import numpy as np
import pandas as pd

METHODS = ["CERTIFAI", "DiCE", "GRPO", "PPO-Standard", "PPO-Custom", "MACE"]

# (coverage %, distance, sparsity, implausibility); MACE row from run_mace.py
METRICS = {
    "Breast Cancer": {
        "CERTIFAI":     (100, 4.02, 3.54, 1.18),
        "DiCE":         (100, 4.23, 1.58, 1.61),
        "GRPO":         (100, 1.80, 1.80, 1.68),
        "PPO-Standard": (100, 4.39, 4.37, 2.54),
        "PPO-Custom":   (100, 4.00, 3.99, 2.63),
        "MACE":         (100, 1.60, 1.50, 1.55),
    },
    "Bank": {
        "CERTIFAI":     (100, 2785.03, 12.89, 412.74),
        "DiCE":         (100,  961.36,  1.47, 545.87),
        "GRPO":         ( 88, 1155.66,  7.27,  36.25),
        "PPO-Standard": (100, 1290.06,  3.23, 883.94),
        "PPO-Custom":   (100, 1360.48,  3.09, 942.38),
        "MACE":         (100,  419.80,  1.10, 297.65),
    },
    "Diabetes": {
        "CERTIFAI":     (100, 96.61, 8.35, 25.06),
        "DiCE":         (100, 113.19, 1.69, 64.03),
        "GRPO":         (100, 40.94, 4.00, 33.84),
        "PPO-Standard": (100, 34.31, 1.17, 30.35),
        "PPO-Custom":   (100, 48.05, 2.54, 38.12),
        "MACE":         (100, 39.42, 1.00, 30.93),
    },
    "Adult Income": {
        "CERTIFAI":     (100, 26028.38, 13.16,  5348.86),
        "DiCE":         (100, 90526.37,  1.32, 54383.87),
        "GRPO":         ( 80,   323.53,  3.75,   137.60),
        "PPO-Standard": ( 90, 25130.64,  2.56,  6888.88),
        "PPO-Custom":   ( 91, 21955.43,  2.64,  1991.37),
        "MACE":         (100,  6917.14,  1.01,  6335.47),
    },
}

# coverage is higher-better; distance/sparsity/implausibility are lower-better
HIGHER_BETTER = (True, False, False, False)


def _norm(values, higher_better):
    # min-max normalize one metric to [0,1] (best=1); constant metric -> 1
    v = np.asarray(values, dtype=float)
    vmin, vmax = v.min(), v.max()
    if vmax == vmin:
        return np.ones_like(v)
    return (v - vmin) / (vmax - vmin) if higher_better else (vmax - v) / (vmax - vmin)


def composite_for_dataset(method_metrics, methods):
    # mean of the four normalized metrics, per method
    mat = np.array([method_metrics[m] for m in methods], dtype=float)
    normed = np.column_stack([_norm(mat[:, j], HIGHER_BETTER[j]) for j in range(4)])
    return dict(zip(methods, normed.mean(axis=1)))


def build_table(methods):
    # composite scores for every dataset -> DataFrame (methods x datasets)
    rows = {ds: composite_for_dataset(mm, methods) for ds, mm in METRICS.items()}
    return pd.DataFrame(rows).reindex(methods)


def with_ranks(df):
    # format each cell as "score (rank)" and return the rank table too
    ranks = df.rank(ascending=False, method="min").astype(int)
    out = df.copy()
    for ds in df.columns:
        out[ds] = [f"{df.loc[m, ds]:.4f} ({ranks.loc[m, ds]})" for m in df.index]
    return out, ranks


def main():
    # validate against the original 5-method table, then recompute with MACE
    df5 = build_table([m for m in METHODS if m != "MACE"])
    print("=== Validation: original 5-method composite scores ===")
    print(df5.round(4).to_string())

    df6 = build_table(METHODS)
    disp, ranks = with_ranks(df6)
    print("\n=== 6-method composite scores (with MACE) ===")
    print(disp.to_string())

    print("\n=== Per-dataset summary ===")
    for ds in df6.columns:
        col = df6[ds]
        best, med = col.idxmax(), col.median()
        print(f"\n{ds}: best = {best} ({col[best]:.4f}); median = {med:.4f}")
        for m in ["PPO-Custom", "PPO-Standard", "MACE"]:
            imp_med = (col[m] - med) / med * 100 if med else float("nan")
            print(f"   {m}: {col[m]:.4f} (rank {int(ranks.loc[m, ds])}), {imp_med:+.1f}% vs median")

    df6.round(4).to_csv("data/composite_scores.csv")
    print("\nSaved -> data/composite_scores.csv")


if __name__ == "__main__":
    main()
