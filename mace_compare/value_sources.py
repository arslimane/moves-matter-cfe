"""Candidate values per feature for the action-space ablation grid.

Sources: "uniform" (grid over [lower, upper]), "quantile" (observed order statistics),
"all" (every observed training value), "increment" (factual +/- range-scaled steps;
+/-1..3 for integer features), "hybrid" (observed values for integer features,
increments for continuous ones), "uniform_full" (uniform grid with as many points as observed values),
"increment_reach" (factual +/- k*range/9, k=1..9: increments that reach the whole range, about as many
in-range moves as the 9 quantiles). Observed values come from the training split only."""

import numpy as np

from our_method import observed_grid

SOURCES = ("uniform", "quantile", "all", "increment", "hybrid", "uniform_full", "increment_reach")


def observed(task, j):
    return np.unique(task.train_frame[task.input_cols[j]].values.astype(float))


def deltas(task, j, source="increment"):
    if source == "increment_reach":  # control for reach: relative steps up to the whole range
        return np.r_[-9:0, 1:10].astype(float) * task._range[j] / 9
    if task.input_cols[j] in task.int_cols:
        return np.array([-3, -2, -1, 1, 2, 3], dtype=float)
    k = np.r_[-10:0, 1:11].astype(float)
    return k * 0.05 * task._range[j]


def base_pool(task, j, source, n_grid=9):
    """Absolute candidate values (factual-independent), or None for relative moves."""
    c = task.input_cols[j]
    if source == "uniform":
        v = np.linspace(task.lower[c], task.upper[c], n_grid)
        return np.unique(np.round(v)) if c in task.int_cols else v
    if source == "uniform_full":  # control for pool size: a uniform grid as large as the observed pool
        v = np.linspace(task.lower[c], task.upper[c], len(observed(task, j)))
        return np.unique(np.round(v)) if c in task.int_cols else v
    if source == "quantile":
        return observed_grid(observed(task, j), n_grid)
    if source == "all":
        return observed(task, j)
    if source == "hybrid":
        return observed(task, j) if c in task.int_cols else None
    if source in ("increment", "increment_reach"):
        return None
    raise ValueError(f"unknown value source {source}")


def value_pool(task, j, factual, source, n_grid=9, direction="any"):
    """Values feature j may take from `factual`: clipped, rounded, factual value removed,
    and filtered by direction ("inc" / "dec" relative to the factual)."""
    c, x = task.input_cols[j], float(factual[j])
    base = base_pool(task, j, source, n_grid)
    vals = base if base is not None else x + deltas(task, j, source)
    vals = np.clip(np.asarray(vals, dtype=float), task.lower[c], task.upper[c])
    if c in task.int_cols:
        vals = np.round(vals)
    vals = np.unique(vals)
    vals = vals[vals != x]
    if direction == "inc":
        vals = vals[vals >= x]
    elif direction == "dec":
        vals = vals[vals <= x]
    return vals
