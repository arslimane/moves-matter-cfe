"""Re-check every stored counterfactual on the rebuilt model and mark those that do not flip the label as
not found. The rebuilt model is trusted only in settings where RGCF-Search (which checks every answer
itself) is fully valid; in the other settings the rows of generic-space policies are dropped, since they
cannot be re-checked. Writes the corrected per-sample file and a report."""
import argparse
import json

import numpy as np
import pandas as pd

from compare import make_task

METRICS = ["distance", "sparsity", "plausibility", "lof_outlier", "iforest_score", "gower_knn", "dist_nominal", "act_violations", "edit", "cf"]


def generic(m):
    return m.split("@")[0].replace("_r", "") in {"ppo", "a2c", "dqn", "ddqn", "grpo"}


def run(inp, out, report):
    r = pd.read_csv(inp, low_memory=False, keep_default_na=False, na_values=[""])
    bad = pd.Series(False, index=r.index)
    drop = pd.Series(False, index=r.index)
    rep = []
    for (ds, mc), g in r[r["found"].astype(float) > 0].groupby(["dataset", "model"]):
        if mc.startswith("rf:"):  # scaling grid: exact solvers and Search only
            continue
        task = make_task(ds, mc, int(g["sample"].max()) + 1)
        cols = task.input_cols
        y0 = {s: task.predict_row(task.round_ints(task.factuals.iloc[s][cols].values.astype(float)))
              for s in g["sample"].unique()}
        X = np.array([json.loads(c) for c in g["cf"]], float)
        inv = pd.Series(task.black_box.predict(X) == np.array([y0[s] for s in g["sample"]]), index=g.index)
        trusted = not inv[g["method"] == "our"].any()
        if trusted:
            bad |= inv.reindex(r.index, fill_value=False)
        else:
            drop |= (r["dataset"] == ds) & (r["model"] == mc) & r["method"].map(generic)
        for m, im in inv.groupby(g["method"]):
            rep.append(dict(dataset=ds, model=mc, method=m, found=len(im), invalid=int(im.sum()), trusted=trusted))
        print(ds, mc, "trusted" if trusted else "NOT trusted", int(inv.sum()), flush=True)
    # the fixed code drops an invalid raw answer before refinement, so its +R row is not found either
    key = ["dataset", "model", "seed", "sample"]
    raw_bad = r[bad].assign(method=r.loc[bad, "method"].str.replace(r"^(\w+?)(@|$)", r"\1_r\2", regex=True))
    raw_bad = raw_bad[raw_bad["method"].map(generic)].set_index(key + ["method"]).index
    bad |= r.set_index(key + ["method"]).index.isin(raw_bad) & (r["found"].astype(float) > 0).values
    r.loc[bad, "found"] = 0
    r.loc[bad, "status"] = "invalid"
    for c in METRICS:
        if c in r:
            r.loc[bad, c] = np.nan
    r = r[~drop]
    r.to_csv(out, index=False)
    pd.DataFrame(rep).to_csv(report, index=False)
    print(f"marked {int(bad.sum())} rows not found, dropped {int(drop.sum())} untrusted generic rows")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--report", default="_results_ijcai/validity_report.csv")
    a = ap.parse_args()
    run(a.inp, a.out, a.report)
