"""
Bridge between the genuine MACE library (datasets + sklearn models) and the
project's reward-guided counterfactual method / RL policies.

It exposes a single `MaceTask` per (dataset, model_class) that gives every
method the *same* black-box model, the *same* factual samples, and the *same*
evaluation metric (MACE's own normalized distance), so the comparison is fair.

Only tree/forest (MACE non-hot) are supported here: each feature is a single
column, which keeps the bridge simple and lets methods operate model-agnostically
through `predict` / `predict_proba` only.
"""

import os
import sys
import numpy as np
import pandas as pd
import torch

# Make the MACE library importable (its modules + its bundled data loaders).
MACE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "mace")
for p in (MACE_DIR, os.path.join(MACE_DIR, "_data_main")):
    if p not in sys.path:
        sys.path.insert(0, p)

import loadData          # noqa: E402  (genuine MACE)
import loadModel         # noqa: E402
import normalizedDistance  # noqa: E402

# Random-forest size used for the forest experiments. The MACE library default is
# 100 trees, on which MACE's SMT search is intractable for the wider datasets; a
# smaller ensemble keeps MACE tractable while remaining a genuine forest.
FOREST_N_ESTIMATORS = 10


class SklearnTorchModel:
    """Wrap an sklearn classifier so it is callable like the project's PyTorch model.

    The env does `softmax(model(tensor))` and `argmax`; returning log-probabilities
    makes softmax recover the sklearn probabilities and preserves argmax == predict.
    """

    def __init__(self, sklearn_model):
        self.sklearn_model = sklearn_model

    def __call__(self, x):
        if isinstance(x, torch.Tensor):
            arr = x.detach().cpu().numpy()
        else:
            arr = np.asarray(x)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        proba = self.sklearn_model.predict_proba(arr)
        logp = np.log(np.clip(proba, 1e-9, 1.0))
        return torch.tensor(logp, dtype=torch.float32)

    # convenience passthroughs (used by CERTIFAI / DiCE / our search)
    def predict(self, arr):
        return self.sklearn_model.predict(np.asarray(arr))

    def predict_proba(self, arr):
        return self.sklearn_model.predict_proba(np.asarray(arr))


class MaceTask:
    def __init__(self, dataset_name, model_class, n_factuals=25, gen_cf_for="neg_only"):
        assert model_class in {"tree", "forest", "mlp"}, "bridge supports non-hot tree/forest/mlp"
        self.dataset_name = dataset_name
        self.model_class = model_class
        self.norm_type = "one_norm"

        # genuine MACE dataset object + sklearn model (non-hot)
        self.dataset_obj = loadData.loadDataset(
            dataset_name, return_one_hot=False, load_from_cache=False, debug_flag=False
        )
        if model_class == "forest":
            # The library default (100 trees) makes MACE's SMT search intractable on
            # the wider datasets. We use a smaller ensemble (FOREST_N_ESTIMATORS) so
            # MACE is tractable, trained on the SAME train split MACE uses, and shared
            # by every method for a fair comparison.
            from sklearn.ensemble import RandomForestClassifier
            X_train, _, y_train, _ = self.dataset_obj.getTrainTestSplit()
            self.sklearn_model = RandomForestClassifier(
                n_estimators=FOREST_N_ESTIMATORS, random_state=0).fit(X_train, y_train)
        elif model_class == "mlp":
            # A neural (multi-layer perceptron) classifier to test generality on a
            # non-tree model: MACE still encodes it (isinstance MLPClassifier) and every
            # model-agnostic method uses only predict/predict_proba.
            from sklearn.neural_network import MLPClassifier
            X_train, _, y_train, _ = self.dataset_obj.getTrainTestSplit()
            self.sklearn_model = MLPClassifier(
                hidden_layer_sizes=(10, 10), max_iter=500, random_state=0).fit(X_train, y_train)
        else:
            self.sklearn_model = loadModel.loadModelForDataset(
                model_class, dataset_name, experiment_folder_name=None)
        self.model = SklearnTorchModel(self.sklearn_model)

        self.input_cols = list(self.dataset_obj.getInputAttributeNames("kurz"))  # x0..xn
        self.output_col = self.dataset_obj.getOutputAttributeNames("kurz")[0]     # 'y'

        # Factuals: test split, restricted to the predicted class MACE explains.
        X_train, X_test, y_train, y_test = self.dataset_obj.getTrainTestSplit()
        pred = self.sklearn_model.predict(X_test)
        test = X_test.copy()
        test[self.output_col] = pred
        if gen_cf_for == "neg_only":
            fac = test[test[self.output_col] == 0]
        elif gen_cf_for == "pos_only":
            fac = test[test[self.output_col] == 1]
        else:
            fac = test
        self.factuals = fac.head(n_factuals).reset_index(drop=True)

        # Integer columns (round our continuous edits back to ints for these).
        self.int_cols = set(self.dataset_obj.getIntegerBasedAttributeNames("kurz")) | \
            set(c for c in self.input_cols
                if self.dataset_obj.attributes_kurz[c].attr_type in
                ("binary", "categorical", "ordinal"))

        # Per-feature bounds (for clipping / search ranges).
        self.lower = {c: self.dataset_obj.attributes_kurz[c].lower_bound for c in self.input_cols}
        self.upper = {c: self.dataset_obj.attributes_kurz[c].upper_bound for c in self.input_cols}

        # Plausibility scaffolding: per-feature range + real instances of the class
        # the counterfactuals flip TO (neg factuals -> positive target, and vice versa).
        self._range = np.array([max(self.upper[c] - self.lower[c], 1e-9)
                                for c in self.input_cols], dtype=float)
        target_cls = 0 if gen_cf_for == "pos_only" else 1
        dfk = self.dataset_obj.data_frame_kurz
        self._plaus_ref = dfk[dfk[self.output_col] == target_cls][self.input_cols].values.astype(float)

    # ----- data export for env-based methods -------------------------------
    def write_env_csv(self, path):
        """Write factual-population data as a plain numeric CSV the PPOEnv can load.

        Columns = input kurz features + a trailing label column (ignored for
        prediction; the env predicts via the model). We use the full balanced
        frame so the env has a realistic data manifold for plausibility.
        """
        df = self.dataset_obj.data_frame_kurz[self.input_cols + [self.output_col]].copy()
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        df.to_csv(path, index=False)
        return path

    # ----- prediction helpers ----------------------------------------------
    def predict_row(self, values):
        """values: 1D array in input_cols order -> int class."""
        return int(self.sklearn_model.predict(np.asarray(values, dtype=float).reshape(1, -1))[0])

    def proba_row(self, values):
        return self.sklearn_model.predict_proba(np.asarray(values, dtype=float).reshape(1, -1))[0]

    # ----- unified MACE metric ---------------------------------------------
    def mace_distance(self, factual_values, cf_values):
        """Normalized one-norm distance (MACE's own metric) between two rows."""
        s1 = {c: float(factual_values[i]) for i, c in enumerate(self.input_cols)}
        s2 = {c: float(cf_values[i]) for i, c in enumerate(self.input_cols)}
        # the metric requires the output key as well
        s1[self.output_col] = False
        s2[self.output_col] = True
        return float(normalizedDistance.getDistanceBetweenSamples(
            s1, s2, self.norm_type, self.dataset_obj))

    def round_ints(self, values):
        out = np.asarray(values, dtype=float).copy()
        for i, c in enumerate(self.input_cols):
            if c in self.int_cols:
                out[i] = float(int(round(out[i])))
            out[i] = min(max(out[i], self.lower[c]), self.upper[c])
        return out
