# RGCF — Reward-Guided CounterFactuals: how the approach works

This document explains, in detail, the counterfactual method implemented in
[`our_method.py`](our_method.py) (class `RGCF`) and how it is evaluated against
MACE in [`bridge.py`](bridge.py) / [`compare.py`](compare.py).

---

## 1. What problem are we solving?

Given a trained classifier `f` and an input `x` that the model predicts as the
**negative** class (`y = f(x) = 0`, e.g. "loan denied"), a **counterfactual
explanation** is the smallest change to `x` that makes the model predict the
**positive** class (`y' = 1`, "loan approved"). A good counterfactual is:

| property | meaning |
|---|---|
| **valid** | the prediction actually flips (`f(x') = y'`) |
| **proximal** | `x'` is close to `x` (small change) |
| **sparse** | few features changed |
| **plausible** | `x'` looks like real data, not an artifact |
| **actionable** | respects what can change (e.g. age can't decrease, sex is fixed) |

These objectives compete: the closest valid point may change many features; the
sparsest may be far.

### Why not just use MACE?

MACE finds the **provably nearest** counterfactual by compiling the model into a
logical (SMT) formula and solving it with the z3 solver. That is optimal but has
three practical problems that RGCF is designed to avoid:

1. **White-box only.** MACE only works for models it can encode (sklearn
   logistic regression, MLP, decision tree, random forest). It cannot explain an
   arbitrary model (e.g. a PyTorch network, a gradient-boosted model, an API).
2. **Slow.** The SMT search takes seconds per instance.
3. **Doesn't scale.** On a 100-tree random forest the solver does not return
   within 200 s for a single instance — it is effectively **intractable**.

RGCF only ever calls `f.predict` / `f.predict_proba`, so it is **model-agnostic**
and fast, and it trades a little optimality for speed and scalability.

---

## 2. The core idea in one sentence

> For each feature, try the **observed data values nearest to the factual first**,
> stop at the first one that flips the prediction, fine-tune it with a binary
> search, and across all features keep the single change with the smallest
> distance.

That produces a **one-feature**, **in-domain**, **near-minimal** counterfactual
using only black-box queries.

---

## 3. The reward

Every candidate `x'` is scored by one tunable reward that linearly combines the
counterfactual properties (`RGCF.reward`):

```
reward(x') =  w_valid · 1[f(x') = target]      # validity (large)
            − w_prox  · d(x, x')               # proximity  (MACE normalized distance)
            − w_spars · (#changed features / m)# sparsity
            − w_plaus · ρ(x')                  # implausibility penalty
```

* `d(x, x')` is **MACE's own normalized one-norm distance** (so we optimize the
  exact metric the comparison is scored on; see `bridge.MaceTask.mace_distance`).
* `ρ(x')` is the distance from `x'` to its nearest neighbour in the training data,
  scaled by the 95th-percentile nearest-neighbour distance (a cheap
  "is this point on the data manifold?" signal, via `sklearn.NearestNeighbors`).
* **Before** a flip is found, the reward instead returns `−1 + p(target | x')`,
  i.e. it follows the target-class probability. This gives a smooth gradient-free
  signal that pushes candidates toward the decision boundary.

Default weights (`w_valid=1.0, w_prox=0.30, w_spars=0.20, w_plaus=0.20`) make
validity dominate, then proximity, then sparsity and plausibility as tie-breakers.

---

## 4. The local, data-driven action space  (the key design choice)

The quality of a search depends entirely on **what moves it can try**. RGCF's
per-feature candidate set (`RGCF._close_values`) is built from:

1. the **values actually observed for that feature in the dataset**
   (`self.values[j] = np.unique(data[:, j])`), not synthetic grid points — this
   keeps every move on the data manifold (good plausibility);
2. **filtered by actionability** — only values that respect the feature's
   direction (`any` / `same-or-increase` / `same-or-decrease`); immutable features
   are excluded entirely (`self.actionable`);
3. **ordered by increasing distance from the current factual value** `x_j`
   (nearest-first).

```python
def _close_values(self, factual, idx):
    c = float(factual[idx])
    vals = [v for v in self.values[idx] if v != c]
    # respect direction (increase-only / decrease-only)
    ...
    vals.sort(key=lambda v: abs(v - c))   # nearest first
    return vals
```

> **Why nearest-first matters.** An earlier version used 9 quantiles spanning the
> whole range of each feature, so the search could only jump to *far* values and
> then walk back. Switching to "observed values, nearest-first" lets it try the
> *smallest* proximal change first and stop at the first flip — this single change
> dropped our mean distance by 2–20× (e.g. Credit/tree `0.0095 → 0.0003`) while
> keeping sparsity at exactly one feature.

---

## 5. Closest single-feature counterfactual

For each actionable feature `j`, `RGCF._flip_value` walks the nearest-first list
and returns the **first value that flips** the prediction:

```python
def _flip_value(self, factual, idx, target):
    hi = None
    for v in self._close_values(factual, idx):     # nearest first
        trial = factual.copy(); trial[idx] = v
        if predict(round(trial)) == target:
            hi = v; break                          # closest observed flip
    if hi is None: return None
    # binary search between the factual value (no flip) and hi (flip)
    lo = factual[idx]
    for _ in range(14):
        mid = (lo + hi) / 2
        if predict(round(mid)) == target: hi = mid
        else:                              lo = mid
    return hi
```

* The loop finds the **nearest observed value** of feature `j` that flips.
* The **binary search** then tightens it to the decision boundary in the
  continuous gap between two observed values (so a real-valued feature lands just
  past the boundary, minimizing distance). Integer / categorical features are
  snapped back to valid values by `round_ints`.

`RGCF._best_single_feature` does this for **every** actionable feature and keeps
the one with the **smallest MACE distance**:

```python
best = argmin over features j of  mace_distance(x, x with only feature j flipped)
```

The result is, by construction, the **best one-feature counterfactual**: sparsity
exactly 1, at the minimum achievable proximity for the chosen feature.

---

## 6. Fallback (keeps coverage at 100%)

Occasionally **no single feature** can flip the prediction on its own. Then RGCF
falls back to a **greedy coordinate ascent** on the reward over the full value
grid (`_candidates` + the main loop in `generate`): repeatedly apply the single
feature-change that most increases the reward until the prediction flips, then run
`_sparsify` (revert any change that isn't needed) and `_refine` (shrink each
changed feature back toward the factual while the flip holds).

This guarantees a valid counterfactual whenever one exists in the action space,
which is why RGCF reaches **100% coverage on every dataset and model** — at the
cost of occasionally changing >1 feature (e.g. mean sparsity 1.4 on the Credit
forest).

---

## 7. The full algorithm

```
RGCF.generate(x):
    target = 1 − f(x)

    # 1) best single-feature counterfactual (the common, sparse case)
    cf = best_single_feature(x, target)
    if cf is not None:
        return cf            # sparsity = 1, near-minimal distance

    # 2) fallback: reward-guided greedy + sparsify + refine
    cf = greedy_ascent(reward)
    cf = sparsify(cf); cf = refine(cf)
    return cf if f(cf) == target else None
```

No training, no gradients, no solver — just black-box `predict` / `predict_proba`
calls.

---

## 8. Worked example (Adult, decision tree)

A 24-year-old, Some-college, Sales worker predicted **≤50K**:

| Feature | Original | RGCF | MACE |
|---|---|---|---|
| Occupation | Sales | Sales | Sales |
| … (10 unchanged) | … | … | … |
| **CapitalGain** | 0 | **7056** | **7567** |
| **Prediction** | ≤50K | **>50K** | **>50K** |
| Distance | — | 0.0059 | 0.0063 |

RGCF scans every feature; for `CapitalGain` the nearest observed value that flips
the tree is ~7567, and the binary search tightens it to 7056 (just past the
boundary), giving the smallest single-feature distance. MACE independently reaches
the same recourse ("acquire capital gains"), slightly farther. Both change **one**
feature; the other eleven are untouched.

---

## 9. Why it works (properties)

* **Validity** — guaranteed when any actionable change flips the model (single
  feature first, greedy fallback otherwise) → 100% coverage in our experiments.
* **Proximity** — enumerating *which* feature and (via binary search) *how far*
  finds the minimum-distance single-feature flip; aggregated distance is within
  ~37% of MACE's exact optimum and beats every other baseline.
* **Sparsity** — single-feature by design (mean ≈ 1.0), the sparsest of all
  methods and the most interpretable form of recourse.
* **Plausibility** — moves are restricted to observed values; the reward also
  penalizes distance to the data manifold.
* **Speed / scalability** — only black-box queries: ~0.3 s/instance on average
  (≈67× faster than MACE) and indifferent to model type or ensemble size.

---

## 10. How it plugs into the fair comparison

`bridge.MaceTask` (in [`bridge.py`](bridge.py)) loads a genuine MACE dataset and
sklearn model (decision tree, or a 10-tree random forest), exposes:

* `predict_row` / `proba_row` — the black-box interface RGCF uses,
* `mace_distance` — MACE's own normalized distance (the shared metric),
* `round_ints`, per-feature bounds, actionability, and the factual population
  (the same test instances every method explains).

`compare.py` runs RGCF, MACE (the **genuine** library), DiCE, CERTIFAI, and the RL
policies (PPO/A2C/DQN/Double-DQN/GRPO) on the **same** instances and scores them
all with `mace_distance`, so the numbers are directly comparable.

---

## 11. Complexity and limitations

* **Cost:** at most `O(m · |V|)` model queries (`m` features, `|V|` observed
  values, with early stopping at the first flip) plus one binary search per
  feature — milliseconds to under a second per instance.
* **Limitations:**
  * RGCF does **not** beat MACE on raw proximity where MACE is tractable (MACE is
    exact; RGCF is a close, fast second).
  * The single-feature bias is a design choice; the fallback can raise sparsity
    when no one feature suffices.
  * Continuous features may land on a binary-search interpolation between two
    observed values; set the search to snap to the nearest observed value if you
    need strictly on-grid counterfactuals.
