"""Training-free optimizers for the action-space ablation grid. Each returns
(cf | None, found, seconds) for one factual, like RGCF.generate."""

import time

import numpy as np

from our_method import RGCF
from value_sources import value_pool


def _rgcf(task, source, n_grid):
    cache = task.__dict__.setdefault("_grid_rgcf", {})
    if (source, n_grid) not in cache:
        cache[(source, n_grid)] = RGCF(task, n_grid=n_grid, value_source=source)
    return cache[(source, n_grid)]


def _pools(task, rg, factual, source, n_grid):
    return [(j, value_pool(task, j, factual, source, n_grid, rg.direction[j]))
            for j in range(rg.n) if rg.actionable[j]]


def exhaustive_budget(task, factual, source, n_grid=9):
    """Number of candidates exhaustive_single_edit scores (no model calls)."""
    rg = _rgcf(task, source, n_grid)
    return sum(len(p) for _, p in _pools(task, rg, factual, source, n_grid))


def exhaustive_single_edit(task, factual, source, n_grid=9):
    """Every single (feature, value) edit from the pool; keep the nearest valid one."""
    t0 = time.perf_counter()
    rg = _rgcf(task, source, n_grid)
    target = 1 - task.predict_row(factual)
    best, best_d = None, np.inf
    for j, pool in _pools(task, rg, factual, source, n_grid):
        for v in pool:
            cand = factual.copy()
            cand[j] = v
            cand = task.round_ints(cand)
            if task.predict_row(cand) == target:
                d = task.mace_distance(factual, cand)
                if d < best_d:
                    best, best_d = cand, d
    return best, best is not None, time.perf_counter() - t0


def greedy(task, factual, source, n_grid=9):
    """RGCF's reward-greedy multi-edit loop + sparsify; no binary refinement."""
    t0 = time.perf_counter()
    rg = _rgcf(task, source, n_grid)
    target = 1 - task.predict_row(factual)
    cur, found = rg.greedy_search(factual, target)
    if found:
        cur = rg._sparsify(factual, cur, target)
    return (cur if found else None), bool(found), time.perf_counter() - t0


def random_search(task, factual, source, budget, seed=0, n_grid=9):
    """Random (feature, value) edits accumulated on the candidate until it flips, then
    restart from the factual; `budget` candidate evaluations; keep the nearest valid."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    rg = _rgcf(task, source, n_grid)
    target = 1 - task.predict_row(factual)
    best, best_d, cur = None, np.inf, factual.copy()
    for _ in range(int(budget)):
        pools = [(j, p) for j, p in _pools(task, rg, cur, source, n_grid) if len(p)]
        if not pools:
            break
        j, pool = pools[rng.integers(len(pools))]
        cur = cur.copy()
        cur[j] = pool[rng.integers(len(pool))]
        cur = task.round_ints(cur)
        if task.predict_row(cur) == target:
            d = task.mace_distance(factual, cur)
            if d < best_d:
                best, best_d = cur.copy(), d
            cur = factual.copy()
    return best, best is not None, time.perf_counter() - t0
