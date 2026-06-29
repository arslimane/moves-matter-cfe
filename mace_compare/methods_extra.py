"""CERTIFAI and DiCE drivers on the MACE bridge (model-agnostic baselines)."""

import os
import sys
import time
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "CounterFactualExplanations_clean", "CERTIFAI"))


class _ProbaModel:
    """CERTIFAI(pytorch=False) calls model.predict(X) and argmaxes -> give it proba."""
    def __init__(self, sk):
        self.sk = sk

    def predict(self, X):
        return self.sk.predict_proba(np.asarray(X, dtype=float))


def _rows(task, name, results):
    """results: list of (found, cf_values_or_None, seconds) aligned with factuals."""
    cols = task.input_cols
    out = []
    for sid, (found, cf, secs) in enumerate(results):
        factual = task.factuals.iloc[sid][cols].values.astype(float)
        if found and cf is not None:
            dist = task.mace_distance(factual, cf)
            nchg = int(np.sum(np.asarray(factual) != np.asarray(cf)))
        else:
            dist, nchg = np.nan, np.nan
        out.append(dict(method=name, dataset=task.dataset_name, model=task.model_class,
                        sample=sid, found=int(bool(found)), distance=dist,
                        sparsity=nchg, time=secs))
    return out


def run_certifai(task, generations=3):
    from CERTIFAI import CERTIFAI
    cols = task.input_cols
    env_csv = task.write_env_csv(os.path.join(HERE, "_results", f"env_{task.dataset_name}_{task.model_class}.csv"))
    fac_df = task.factuals[cols + [task.output_col]].copy()

    cert = CERTIFAI(dataset_path=env_csv)
    cert.set_constraints(cert.tab_dataset)
    cert.set_population(cert.tab_dataset)
    cert.set_distance("automatic", cert.tab_dataset)

    t0 = time.perf_counter()
    cert.fit(model=_ProbaModel(task.sklearn_model), x=fac_df, pytorch=False,
             classification=True, generations=generations, final_k=1, verbose=False)
    total = time.perf_counter() - t0
    per = total / max(len(fac_df), 1)

    results = []
    for (sample, counterfacts, _dist) in cert.results:
        if counterfacts:
            cf = task.round_ints(np.asarray(counterfacts[0][:len(cols)], dtype=float))
            factual = sample[cols].values[0].astype(float)
            found = task.predict_row(cf) != task.predict_row(factual)
            results.append((found, cf if found else None, per))
        else:
            results.append((False, None, per))
    # cert.results may be shorter if class_specific filtered; pad
    while len(results) < len(task.factuals):
        results.append((False, None, per))
    return _rows(task, "certifai", results[:len(task.factuals)])


def run_dice(task, total_CFs=1):
    import dice_ml
    cols = task.input_cols
    df = task.dataset_obj.data_frame_kurz[cols + [task.output_col]].copy()
    df[task.output_col] = df[task.output_col].astype(int)
    d = dice_ml.Data(dataframe=df, continuous_features=list(cols), outcome_name=task.output_col)
    m = dice_ml.Model(model=task.sklearn_model, backend="sklearn")
    exp = dice_ml.Dice(d, m, method="random")

    results = []
    for sid in range(len(task.factuals)):
        factual = task.factuals.iloc[sid][cols].values.astype(float)
        query = pd.DataFrame([factual], columns=list(cols))
        t0 = time.perf_counter()
        try:
            res = exp.generate_counterfactuals(query, total_CFs=total_CFs, desired_class="opposite")
            secs = time.perf_counter() - t0
            cf_df = res.cf_examples_list[0].final_cfs_df
            if cf_df is None or len(cf_df) == 0:
                results.append((False, None, secs)); continue
            cf = task.round_ints(cf_df[cols].iloc[0].values.astype(float))
            found = task.predict_row(cf) != task.predict_row(factual)
            results.append((found, cf if found else None, secs))
        except Exception:
            results.append((False, None, time.perf_counter() - t0))
    return _rows(task, "dice", results)
