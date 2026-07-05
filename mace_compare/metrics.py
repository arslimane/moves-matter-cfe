"""
Shared per-sample metric assembly so every method reports the SAME counterfactual
properties, computed the SAME way.

Properties per counterfactual:
  * validity   -> `found` (coverage when averaged)
  * proximity  -> `distance` (MACE normalized one-norm)
  * sparsity   -> number of features changed
  * plausibility -> how on-manifold the CF is: mean normalized-L1 distance to its
    k nearest REAL instances of the target class (lower = more plausible)
  * cost       -> `time` (per-sample generation seconds) and `train_time`
    (one-time policy-training seconds; 0 for search-based methods)

`plausibility` uses the same per-feature range normalization as `mace_distance`,
so it is on the same [0,1]-ish scale and comparable across methods and datasets.
Tasks expose `_plaus_ref` (target-class feature rows) and `_range` (per-feature
range); if either is missing plausibility is NaN and simply omitted from means.
"""

import numpy as np


def plausibility(task, cf_values, k=5):
    """Mean normalized-L1 distance from `cf_values` to its k nearest target-class
    data points. Lower means the counterfactual looks more like a genuine instance
    of the class it now belongs to (i.e. it is more plausible / on-manifold)."""
    ref = getattr(task, "_plaus_ref", None)
    rng = getattr(task, "_range", None)
    if ref is None or rng is None or len(ref) == 0:
        return np.nan
    b = np.asarray(cf_values, dtype=float).reshape(1, -1)
    d = np.mean(np.abs(ref - b) / rng, axis=1)      # per-neighbour normalized L1
    kk = min(k, len(d))
    return float(np.mean(np.partition(d, kk - 1)[:kk]))


def build_row(task, method, sid, factual, cf, found, gen_time, train_time=0.0):
    """Assemble one per-sample result row (all methods route through this)."""
    if found and cf is not None:
        dist = task.mace_distance(factual, cf)
        nchg = int(np.sum(np.asarray(factual) != np.asarray(cf)))
        plaus = plausibility(task, cf)
    else:
        dist = nchg = plaus = np.nan
    return dict(method=method, dataset=task.dataset_name, model=task.model_class,
                sample=sid, found=int(bool(found)), distance=dist, sparsity=nchg,
                plausibility=plaus, time=round(float(gen_time), 4),
                train_time=round(float(train_time), 4))
