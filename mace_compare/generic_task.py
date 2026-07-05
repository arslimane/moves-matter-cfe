"""
GenericTask: a CSV-backed drop-in for MaceTask, for datasets outside MACE's
built-in loaders (e.g. bank, diabetes).

It exposes the same interface the model-agnostic methods use (RGCF / RGCF-RL,
the generic-RL env, DiCE, CERTIFAI):
  input_cols, output_col, factuals, int_cols, lower, upper,
  sklearn_model, model, predict_row, proba_row, round_ints,
  mace_distance, write_env_csv, and a dataset_obj shim
  (data_frame_kurz, attributes_kurz).

MACE itself is NOT supported here (it needs an SMT encoding of the dataset);
these tasks are scored with the same normalized one-norm distance as the rest.
"""

import os
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from bridge import SklearnTorchModel, FOREST_N_ESTIMATORS
import loadData  # genuine MACE (importable: bridge put the MACE dir on sys.path)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

# dataset_name -> (csv path, outcome column)
REGISTRY = {
    "bank": (os.path.join(ROOT, "CounterFactualExplanations_PPO_MCTS", "data", "bank.csv"), "y"),
    "diabetes": (os.path.join(ROOT, "CounterFactualExplanations_PPO_MCTS", "data", "diabetes.csv"), "Outcome"),
}


class GenericTask:
    def __init__(self, dataset_name, model_class, n_factuals=25, gen_cf_for="neg_only", seed=0):
        assert model_class in {"tree", "forest", "mlp"}
        assert dataset_name in REGISTRY, f"unknown generic dataset {dataset_name}"
        self.dataset_name = dataset_name
        self.model_class = model_class
        self.norm_type = "one_norm"

        path, outcome = REGISTRY[dataset_name]
        df = pd.read_csv(path).dropna().reset_index(drop=True)
        self.input_cols = [c for c in df.columns if c != outcome]
        self.output_col = "y"  # canonical name used across the harness

        # label-encode categorical (object) columns and the outcome to integers
        enc = df[self.input_cols].copy()
        self._int_like = set()
        for c in self.input_cols:
            if enc[c].dtype == object:
                enc[c] = LabelEncoder().fit_transform(enc[c].astype(str))
                self._int_like.add(c)
            else:
                col = enc[c].astype(float)
                if np.allclose(col.values, np.round(col.values)):
                    self._int_like.add(c)
                enc[c] = col
        y = df[outcome]
        if y.dtype == object:
            y = LabelEncoder().fit_transform(y.astype(str))
        y = np.asarray(y).astype(int)

        self.data_frame = enc.copy()
        self.data_frame[self.output_col] = y

        X = enc.values.astype(float)
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=seed, stratify=y)
        if model_class == "forest":
            self.sklearn_model = RandomForestClassifier(
                n_estimators=FOREST_N_ESTIMATORS, random_state=0).fit(Xtr, ytr)
        elif model_class == "mlp":
            from sklearn.neural_network import MLPClassifier
            self.sklearn_model = MLPClassifier(
                hidden_layer_sizes=(10, 10), max_iter=500, random_state=0).fit(Xtr, ytr)
        else:
            self.sklearn_model = DecisionTreeClassifier(random_state=0).fit(Xtr, ytr)
        self.model = SklearnTorchModel(self.sklearn_model)

        # bounds, integer columns, attribute shim (all features mutable, no direction)
        self.lower = {c: float(enc[c].min()) for c in self.input_cols}
        self.upper = {c: float(enc[c].max()) for c in self.input_cols}
        self._range = np.array([max(self.upper[c] - self.lower[c], 1e-9)
                                for c in self.input_cols], dtype=float)
        # Plausibility reference: real instances of the class the CFs flip TO.
        target_cls = 0 if gen_cf_for == "pos_only" else 1
        self._plaus_ref = self.data_frame[self.data_frame[self.output_col] == target_cls][
            self.input_cols].values.astype(float)
        self.int_cols = set(self._int_like)
        attrs = {c: SimpleNamespace(mutability=True, actionability="any",
                                    lower_bound=self.lower[c], upper_bound=self.upper[c],
                                    attr_type="numeric")
                 for c in self.input_cols}
        self.dataset_obj = SimpleNamespace(data_frame_kurz=self.data_frame,
                                           attributes_kurz=attrs)

        # genuine MACE Dataset object (kurz names x0..xn) so the SMT solver can run;
        # all features are mutable/non-hot, so MACE's one-norm distance equals the
        # normalized L1 used to score every other method (mace_distance below).
        self.mace_dataset = self._build_mace_dataset()

        # factuals: test rows predicted as the target (negative) class
        pred = self.sklearn_model.predict(Xte)
        test = pd.DataFrame(Xte, columns=self.input_cols)
        test[self.output_col] = pred
        if gen_cf_for == "neg_only":
            fac = test[test[self.output_col] == 0]
        elif gen_cf_for == "pos_only":
            fac = test[test[self.output_col] == 1]
        else:
            fac = test
        self.factuals = fac.head(n_factuals).reset_index(drop=True)

    # ----- data export for env-based methods -------------------------------
    def write_env_csv(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.data_frame[self.input_cols + [self.output_col]].to_csv(path, index=False)
        return path

    # ----- prediction helpers ----------------------------------------------
    def predict_row(self, values):
        return int(self.sklearn_model.predict(np.asarray(values, dtype=float).reshape(1, -1))[0])

    def proba_row(self, values):
        return self.sklearn_model.predict_proba(np.asarray(values, dtype=float).reshape(1, -1))[0]

    # ----- shared metric: normalized one-norm (per-feature range-scaled L1) --
    def mace_distance(self, factual_values, cf_values):
        a = np.asarray(factual_values, dtype=float)
        b = np.asarray(cf_values, dtype=float)
        return float(np.mean(np.abs(a - b) / self._range))

    def round_ints(self, values):
        out = np.asarray(values, dtype=float).copy()
        for i, c in enumerate(self.input_cols):
            if c in self.int_cols:
                out[i] = float(int(round(out[i])))
            out[i] = min(max(out[i], self.lower[c]), self.upper[c])
        return out

    # ----- genuine MACE Dataset (kurz x0..xn, all mutable, non-hot) ----------
    def _build_mace_dataset(self):
        long_in = list(self.input_cols)
        out_long = "label"
        df_long = self.data_frame[long_in].copy()
        df_long[out_long] = self.data_frame[self.output_col].values
        attrs = {}
        for i, c in enumerate(long_in):
            atype = "numeric-int" if c in self._int_like else "numeric-real"
            lo, hi = float(self.lower[c]), float(self.upper[c])
            if hi <= lo:
                hi = lo + 1.0
            attrs[c] = loadData.DatasetAttribute(
                attr_name_long=c, attr_name_kurz=f"x{i}", attr_type=atype,
                node_type="input", actionability="any", mutability=True,
                parent_name_long=-1, parent_name_kurz=-1, lower_bound=lo, upper_bound=hi)
        attrs[out_long] = loadData.DatasetAttribute(
            attr_name_long=out_long, attr_name_kurz="y", attr_type="binary",
            node_type="output", actionability="none", mutability=False,
            parent_name_long=-1, parent_name_kurz=-1, lower_bound=0, upper_bound=1)
        return loadData.Dataset(df_long, attrs, is_one_hot=False, dataset_name=self.dataset_name)
