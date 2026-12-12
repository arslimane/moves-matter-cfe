"""Per-counterfactual quality beyond distance: joint plausibility (LOF, IsolationForest,
Gower kNN), distance with indicator cost on nominal features, and violations of a
declared actionability rule set (evaluation only; no method is given these rules)."""

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor

# Declared actionability (long feature names): "fixed" = protected/immutable, "inc" = may only increase.
DECLARED = {
    "adult": {"Sex": "fixed", "NativeCountry": "fixed", "Age": "inc"},
    "compass": {"Race": "fixed", "Sex": "fixed", "AgeGroup": "inc"},
    "credit": {"isMale": "fixed", "AgeGroup": "inc"},
    "german": {"Gender": "fixed", "ForeignWorker": "fixed", "Age": "inc"},
    "bank": {"age": "inc"},
    "diabetes": {"Age": "inc", "Pregnancies": "inc"},
    "heloc": {},
}


def long_names(task):
    attrs = getattr(task.dataset_obj, "attributes_kurz", {})
    return [getattr(attrs.get(c), "attr_name_long", c) or c for c in task.input_cols]


def declared_directions(task):
    rules = DECLARED.get(task.dataset_name, {})
    return [rules.get(n, "any") for n in long_names(task)]


def _fit(task):
    if getattr(task, "_quality_fit", None) is None:
        ref = task._plaus_ref / task._range
        task._quality_fit = (
            LocalOutlierFactor(n_neighbors=20, novelty=True).fit(ref),
            IsolationForest(random_state=0).fit(ref),
            np.array([c in task.nominal_cols for c in task.input_cols]),
            declared_directions(task),
        )
    return task._quality_fit


def _mixed_cost(a, b, rng, nominal):
    """Per-feature cost: range-scaled |diff| for numeric, 0/1 for nominal (Gower)."""
    d = np.abs(a - b) / rng
    return np.where(nominal, (np.abs(a - b) > 0).astype(float), d)


def cf_quality(task, factual, cf, k=5):
    lof, iso, nominal, dirs = _fit(task)
    f, x = np.asarray(factual, float), np.asarray(cf, float)
    xs = (x / task._range).reshape(1, -1)
    gower = _mixed_cost(task._plaus_ref, x.reshape(1, -1), task._range, nominal).mean(axis=1)
    kk = min(k, len(gower))
    viol = sum(1 for j, d in enumerate(dirs)
               if (d == "fixed" and x[j] != f[j]) or (d == "inc" and x[j] < f[j]))
    return dict(lof_outlier=int(lof.predict(xs)[0] == -1),
                iforest_score=float(iso.score_samples(xs)[0]),
                gower_knn=float(np.mean(np.partition(gower, kk - 1)[:kk])),
                dist_nominal=float(_mixed_cost(f, x, task._range, nominal).mean()),
                act_violations=int(viol))
