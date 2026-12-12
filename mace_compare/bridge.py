"""MaceTask: wraps a MACE dataset + sklearn model so every method sees the same
model, factuals, and normalized-distance metric. Non-hot encoding only."""

import os
import sys
import numpy as np
import pandas as pd
import torch

# Make the MACE library importable (its modules + its bundled data loaders).
MACE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "mace")
# Always move MACE's dirs to the front: CounterFactualExplanations_clean also has a
# utils.py, and a spawned worker re-runs compare.py's path inserts before this one.
for p in (os.path.join(MACE_DIR, "_data_main"), MACE_DIR):
    while p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)

import loadData          # noqa: E402
import loadModel         # noqa: E402
import normalizedDistance  # noqa: E402
from query_count import CountingModel  # noqa: E402

from models import FOREST_N_ESTIMATORS, build_model, mace_ok, valid_model_class  # noqa: E402,F401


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
        assert valid_model_class(model_class), f"unknown model class {model_class}"
        self.dataset_name = dataset_name
        self.model_class = model_class
        self.norm_type = "one_norm"

        # MACE dataset object + sklearn model (non-hot)
        self.dataset_obj = loadData.loadDataset(
            dataset_name, return_one_hot=False, load_from_cache=False, debug_flag=False
        )
        if model_class != "tree":
            X_train, _, y_train, _ = self.dataset_obj.getTrainTestSplit()
            # MACE's loaders give bounded features; MLPs stay unscaled so MACE can encode them
            self.sklearn_model = build_model(model_class, X_train, y_train, scale=False)
        else:
            # MACE's DecisionTreeClassifier() draws on numpy's global RNG; the exact-solver worker
            # rebuilds this task in its own process, so pin it or the two explain different trees.
            rng_state = np.random.get_state()
            np.random.seed(loadModel.RANDOM_SEED)
            try:
                self.sklearn_model = loadModel.loadModelForDataset(
                    model_class, dataset_name, experiment_folder_name=None)
            finally:
                np.random.set_state(rng_state)
        self.mace_ok = mace_ok(model_class, scaled_mlp=False)
        self.black_box = CountingModel(self.sklearn_model)  # every black-box query goes through this
        self.model = SklearnTorchModel(self.black_box)

        self.input_cols = list(self.dataset_obj.getInputAttributeNames("kurz"))  # x0..xn
        self.output_col = self.dataset_obj.getOutputAttributeNames("kurz")[0]     # 'y'

        # Factuals: test split, restricted to the predicted class MACE explains.
        X_train, X_test, y_train, y_test = self.dataset_obj.getTrainTestSplit()
        self.train_frame = X_train[self.input_cols].reset_index(drop=True)  # action space + reward NN
        self.train_labels = np.asarray(y_train).astype(int)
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

        self.nominal_cols = {c for c in self.input_cols
                             if self.dataset_obj.attributes_kurz[c].attr_type == "categorical"}

        # Per-feature bounds (for clipping / search ranges).
        self.lower = {c: self.dataset_obj.attributes_kurz[c].lower_bound for c in self.input_cols}
        self.upper = {c: self.dataset_obj.attributes_kurz[c].upper_bound for c in self.input_cols}

        # per-feature range + target-class rows, used by metrics.plausibility
        self._range = np.array([max(self.upper[c] - self.lower[c], 1e-9)
                                for c in self.input_cols], dtype=float)
        target_cls = 0 if gen_cf_for == "pos_only" else 1
        # training split only: detectors must not see the test rows whose CFs they judge
        self._plaus_ref = self.train_frame[self.train_labels == target_cls][self.input_cols].values.astype(float)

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
        return int(self.black_box.predict(np.asarray(values, dtype=float).reshape(1, -1))[0])

    def proba_row(self, values):
        return self.black_box.predict_proba(np.asarray(values, dtype=float).reshape(1, -1))[0]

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
