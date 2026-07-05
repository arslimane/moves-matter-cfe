"""Pretty-print the comparison as per-model tables (methods x datasets)."""
import os
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(HERE, "_results", "compare_summary.csv"))

METHOD_ORDER = ["our", "mace", "dice", "certifai", "ppo", "a2c", "dqn", "ddqn", "grpo"]
NOTE = {("adult", "forest", "mace"): "intractable",
        ("credit", "forest", "mace"): "intractable"}


def block(model, metric, fmt):
    sub = df[df.model == model]
    datasets = sorted(sub.dataset.unique())
    print(f"\n### {model} models — {metric}")
    header = "| method | " + " | ".join(datasets) + " |"
    print(header)
    print("|" + "---|" * (len(datasets) + 1))
    for m in METHOD_ORDER:
        cells = []
        for d in datasets:
            r = sub[(sub.dataset == d) & (sub.method == m)]
            if len(r) == 0:
                cells.append(NOTE.get((d, model, m), "—"))
            else:
                cells.append(fmt(r.iloc[0][metric]))
        print(f"| {m} | " + " | ".join(cells) + " |")


for model in ["tree", "forest"]:
    block(model, "coverage_pct", lambda v: f"{v:.0f}%")
    block(model, "mean_distance", lambda v: f"{v:.4f}")
    block(model, "mean_sparsity", lambda v: f"{v:.2f}")
    if "mean_plausibility" in df.columns:
        block(model, "mean_plausibility", lambda v: f"{v:.4f}")
    block(model, "mean_time_s", lambda v: f"{v:.2f}s")
    if "train_time_s" in df.columns:
        block(model, "train_time_s", lambda v: f"{v:.1f}s")
