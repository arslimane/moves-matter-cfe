"""RGCF: reward-guided counterfactual search over observed feature values.
Model-agnostic (predict/predict_proba only); reward = validity + proximity
+ sparsity + plausibility."""
import os

import time
import numpy as np
from sklearn.neighbors import NearestNeighbors


def observed_grid(pool, n_grid):
    """Sorted unique pool values, thinned to <= n_grid observed order statistics."""
    pool = np.unique(np.asarray(pool, dtype=float))
    if len(pool) <= n_grid:
        return pool
    return np.unique(np.quantile(pool, np.linspace(0, 1, n_grid), method="nearest"))


class RGCF:
    def __init__(self, task, w_valid=1.0, w_prox=0.30, w_spars=0.20,
                 w_plaus=0.20, max_iters=200, n_grid=9, seed=0, value_source=None, both_stages=False):
        self.task = task
        # None = RGCF-Search as reported (scan: all observed values, fallback: quantile grid);
        # a source name from value_sources.SOURCES sets both pools (ablation grid)
        self.value_source = value_source
        self.both_stages = both_stages  # also run the multi-edit stage when a single edit flips; keep the closer
        self.w_valid, self.w_prox, self.w_spars = w_valid, w_prox, w_spars
        self.w_plaus = w_plaus
        if os.environ.get("RGCF_WEIGHTS"):  # weight-sensitivity sweep: "wv,wp,ws,wl"
            self.w_valid, self.w_prox, self.w_spars, self.w_plaus = map(float, os.environ["RGCF_WEIGHTS"].split(","))
        self.max_iters = max_iters
        self.n_grid = n_grid
        self.rng = np.random.default_rng(seed)

        cols = task.input_cols
        self.n = len(cols)
        # nominal codes carry no order: never bisect between two of them
        self.nominal = [c in getattr(task, "nominal_cols", set()) for c in cols]
        # actionable + mutable mask and per-feature candidate value pools (data-driven)
        df = task.train_frame  # observed values from the training split only
        self.values = [np.unique(df[c].values.astype(float)) for c in cols]
        self.actionable = []
        self.direction = []  # 'any' / 'inc' / 'dec' / None(fixed)
        for c in cols:
            a = task.dataset_obj.attributes_kurz[c]
            # MACE (counterfactual mode): only truly immutable features are frozen;
            # a mutable-but-non-actionable feature MAY change in the counterfactual.
            if a.mutability is False:
                self.actionable.append(False); self.direction.append(None)
            else:
                self.actionable.append(True)
                self.direction.append({"any": "any", "same-or-increase": "inc",
                                       "same-or-decrease": "dec", "none": "any"}.get(a.actionability, "any"))
        # plausibility: nearest-neighbour distance scale over the data manifold
        X = df[cols].values.astype(float)
        self._nn = NearestNeighbors(n_neighbors=1).fit(X)
        d, _ = self._nn.kneighbors(X[: min(2000, len(X))], n_neighbors=2)
        self._plaus_scale = max(float(np.percentile(d[:, 1], 95)), 1e-6)

    # ---- candidate generation: per-feature data-driven moves ----------------
    def _candidates(self, factual, cur, idx):
        c = self.task.input_cols[idx]
        cur_v = cur[idx]
        if self.value_source is not None:
            from value_sources import value_pool
            pool = value_pool(self.task, idx, factual, self.value_source, self.n_grid,
                              self.direction[idx])
            return [float(v) for v in pool if v != cur_v]
        pool = self.values[idx]
        pool = observed_grid(pool, self.n_grid)
        out = []
        for v in pool:
            if v == cur_v:
                continue
            d = self.direction[idx]
            if d == "inc" and v < factual[idx]:
                continue
            if d == "dec" and v > factual[idx]:
                continue
            out.append(float(v))
        return out

    def _close_values(self, factual, idx):
        """Local action space: observed values for feature `idx`, nearest-first.

        Data-driven (keeps plausibility) and ordered by closeness to the factual so
        the search tries small proximal moves before larger ones.
        """
        c = float(factual[idx])
        d = self.direction[idx]
        if self.value_source is not None:
            from value_sources import value_pool
            vals = value_pool(self.task, idx, factual, self.value_source, self.n_grid, d).tolist()
            return sorted(vals, key=lambda v: abs(v - c))
        vals = [float(v) for v in self.values[idx] if float(v) != c]
        if d == "inc":
            vals = [v for v in vals if v >= factual[idx]]
        elif d == "dec":
            vals = [v for v in vals if v <= factual[idx]]
        vals.sort(key=lambda v: abs(v - c))
        return vals

    # ---- reward ------------------------------------------------------------
    def _plaus(self, cand):
        d, _ = self._nn.kneighbors(np.asarray(cand, float).reshape(1, -1), n_neighbors=1)
        return float(d[0, 0])

    def reward(self, factual, cand, target):
        proba = self.task.proba_row(cand)
        pred = int(np.argmax(proba))
        if pred != target:  # not yet valid: shape toward target confidence
            return -1.0 + float(proba[target])
        dist = self.task.mace_distance(factual, cand)            # in [0,1]
        nchg = int(np.sum(np.asarray(factual, float) != np.asarray(cand, float)))
        spars = nchg / self.n
        plaus = min(self._plaus(cand) / self._plaus_scale, 1.0)
        return (self.w_valid
                - self.w_prox * dist
                - self.w_spars * spars
                - self.w_plaus * plaus)

    # ---- closest single-feature counterfactual -----------------------------
    def _flip_value(self, factual, idx, target, steps=14):
        """Closest value of feature `idx` (to the factual) that flips to `target`.

        Walk observed values nearest-first, keeping the first flip on EACH side of the factual
        (a nearer boundary can sit behind a farther representative), bisect each gap between the
        factual and its flip, and return the closer result; None if no observed value flips.
        """
        x = float(factual[idx])
        first = {}  # side (+1 / -1) -> first flipping observed value on that side
        for v in self._close_values(factual, idx):
            side = 1 if v > x else -1
            if side in first:
                continue
            trial = factual.copy(); trial[idx] = v
            if self.task.predict_row(self.task.round_ints(trial)) == target:
                first[side] = float(v)
                if len(first) == 2:
                    break
        if not first or self.nominal[idx]:  # nominal codes carry no order: no bisection
            return min(first.values(), key=lambda v: abs(v - x)) if first else None
        best = None
        for hi in first.values():
            lo = x  # factual side (does not flip)
            for _ in range(steps):
                mid = (lo + hi) / 2.0
                trial = factual.copy(); trial[idx] = mid
                if self.task.predict_row(self.task.round_ints(trial)) == target:
                    hi = mid
                else:
                    lo = mid
            if best is None or abs(hi - x) < abs(best - x):
                best = hi
        return best

    def _best_single_feature(self, factual, target):
        """Among all single-feature flips, the one with minimum MACE distance."""
        best_cf, best_d = None, np.inf
        for idx in range(self.n):
            if not self.actionable[idx]:
                continue
            v = self._flip_value(factual, idx, target)
            if v is None:
                continue
            cand = factual.copy(); cand[idx] = v
            cf = self.task.round_ints(cand)
            if self.task.predict_row(cf) != target:
                continue  # rounding may undo a borderline flip
            d = self.task.mace_distance(factual, cf)
            if d < best_d:
                best_d, best_cf = d, cf
        return best_cf

    # ---- guided local search -----------------------------------------------
    def generate(self, factual_values):
        t0 = time.perf_counter()
        factual = self.task.round_ints(factual_values)
        target = 1 - self.task.predict_row(factual)

        # 1) closest single-feature counterfactual (keeps sparsity = 1)
        cf1 = self._best_single_feature(factual, target)
        if cf1 is not None and not self.both_stages:
            return cf1, True, time.perf_counter() - t0

        # 2) fallback: reward-guided greedy over the full grid (preserves coverage)
        cur, found = self.greedy_search(factual, target)
        if found:
            cur = self._sparsify(factual, cur, target)
            cur = self._refine(factual, cur, target)
            found = self.task.predict_row(cur) == target
        if cf1 is not None and (not found or self.task.mace_distance(factual, cf1) <= self.task.mace_distance(factual, cur)):
            cur, found = cf1, True
        elapsed = time.perf_counter() - t0
        return (cur if found else None), found, elapsed

    def greedy_search(self, factual, target):
        """Reward-greedy multi-edit search; -> (candidate, found)."""
        cur = factual.copy()
        cur_r = self.reward(factual, cur, target)

        for _ in range(self.max_iters):
            best_move, best_r = None, cur_r
            for idx in range(self.n):
                if not self.actionable[idx]:
                    continue
                for v in self._candidates(factual, cur, idx):
                    cand = cur.copy(); cand[idx] = v
                    cand = self.task.round_ints(cand)
                    r = self.reward(factual, cand, target)
                    if r > best_r:
                        best_r, best_move = r, (idx, v)
            if best_move is None:
                break
            idx, v = best_move
            cur[idx] = v
            cur = self.task.round_ints(cur)
            cur_r = best_r
        return cur, self.task.predict_row(cur) == target

    def refine_cf(self, factual, cf, target):
        """Sparsify then shrink each edit toward the factual; keep `cf` if the result is not valid."""
        out = self._refine(factual, self._sparsify(factual, cf, target), target)
        return out if self.task.predict_row(out) == target else cf

    def _refine(self, factual, cf, target, steps=12):
        """Shrink each changed feature back toward the factual while the flip holds."""
        cf = cf.copy()
        for i in range(self.n):
            if factual[i] == cf[i] or self.nominal[i]:
                continue
            lo, hi = float(factual[i]), float(cf[i])  # lo=factual side, hi=current cf
            for _ in range(steps):
                mid = (lo + hi) / 2.0
                trial = cf.copy(); trial[i] = mid
                trial = self.task.round_ints(trial)
                if self.task.predict_row(trial) == target:
                    hi = mid  # can move closer to factual
                else:
                    lo = mid
            trial = cf.copy(); trial[i] = hi
            cf = self.task.round_ints(trial)
        return cf

    def _sparsify(self, factual, cf, target):
        """Revert changed features to the factual value when the flip survives."""
        cf = cf.copy()
        # revert the changes that cost the most distance first
        changed = [i for i in range(self.n) if factual[i] != cf[i]]
        changed.sort(key=lambda i: abs(float(cf[i]) - float(factual[i])), reverse=True)
        for i in changed:
            trial = cf.copy(); trial[i] = factual[i]
            trial = self.task.round_ints(trial)
            if self.task.predict_row(trial) == target:
                cf = trial
        return cf
