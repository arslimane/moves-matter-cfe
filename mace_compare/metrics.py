"""Per-sample metric rows shared by all methods: found, distance, sparsity,
plausibility (kNN distance to target-class points), time, train_time."""

import json

import numpy as np

from plaus_metrics import cf_quality

CHANGE_TOL = 1e-9  # fraction of a feature's range; below it a change is float noise
QUALITY_KEYS = ("lof_outlier", "iforest_score", "gower_knn", "dist_nominal", "act_violations")


def plausibility(task, cf_values, k=5):
    """Mean normalized-L1 distance from cf_values to its k nearest target-class points."""
    ref = getattr(task, "_plaus_ref", None)
    rng = getattr(task, "_range", None)
    if ref is None or rng is None or len(ref) == 0:
        return np.nan
    b = np.asarray(cf_values, dtype=float).reshape(1, -1)
    d = np.mean(np.abs(ref - b) / rng, axis=1)
    kk = min(k, len(d))
    return float(np.mean(np.partition(d, kk - 1)[:kk]))


def build_row(task, method, sid, factual, cf, found, gen_time, train_time=0.0,
              queries=None, train_queries=0, seed=0, status=None):
    """One per-sample result row."""
    quality = dict.fromkeys(QUALITY_KEYS, np.nan)
    if found and cf is not None:
        f = np.asarray(factual, dtype=float)
        delta = np.abs(np.asarray(cf, dtype=float) - f) / task._range
        x = np.where(delta > CHANGE_TOL, np.asarray(cf, dtype=float), f)  # metrics ignore float noise
        quality = cf_quality(task, f, x)
        dist = task.mace_distance(f, x)
        nchg = int(np.sum(delta > CHANGE_TOL))
        plaus = plausibility(task, x)
        edit = json.dumps({c: round(float(v), 4) for c, v in zip(task.input_cols, delta) if v > CHANGE_TOL})
    else:
        dist = nchg = plaus = np.nan
        edit = ""
    return dict(method=method, dataset=task.dataset_name, model=task.model_class,
                sample=sid, found=int(bool(found)), distance=dist, sparsity=nchg,
                plausibility=plaus, time=round(float(gen_time), 4),
                train_time=round(float(train_time), 4),
                queries=int(task.black_box.rows) if queries is None else queries,
                train_queries=int(train_queries), seed=int(seed),
                status=status or ("ok" if found else "fail"),
                **quality,
                edit=edit,  # per-feature |cf - x| / range, changed features only
                cf=json.dumps([float(v) for v in cf]) if (found and cf is not None) else "")
