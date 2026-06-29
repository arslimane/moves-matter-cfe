# MACE baseline: clean-room reimplementation of Yang et al. 2022 (arXiv:2205.15540).
import os
import time
import logging
import argparse
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from Classifier_model import load_classifier_with_preprocessing
from PPO_env import PPOEnv
from utils import get_metrics

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("MACE")

SEED = 42
N_INSTANCES = 100
MAX_FEATURES = 10          # max features MACE may change (sparsity bound)
CONT_GRID = 11             # candidate values per continuous feature
FINE_TUNE_STEPS = 12       # binary-search steps for fine-tuning

DATASETS = [
    ("breast_cancer", "data/breast_cancer.csv", "classification_models/breast_cancer_model.pt"),
    ("diabetes",      "data/diabetes.csv",      "classification_models/diabetes_model.pt"),
    ("adult",         "data/adult.csv",         "classification_models/adult_model.pt"),
    ("bank",          "data/bank.csv",          "classification_models/bank_model.pt"),
]


class MACE:
    def __init__(self, env: PPOEnv, constraints: Optional[Dict[str, str]] = None):
        # cache feature types and candidate values/ranges per feature
        self.env = env
        self.constraints = constraints or {}
        self.feature_order = env.feature_order
        self.tab = env.tab_dataset
        self.continuous_columns = env.continuous_columns
        self.categorical_columns = env.categorical_columns
        self.cat_idx = set(env.categorical_indices)

        self.cat_values: Dict[int, List] = {}
        self.cont_range: Dict[int, Tuple[float, float, bool]] = {}
        for i, col in enumerate(self.feature_order):
            if i in self.cat_idx:
                self.cat_values[i] = list(pd.unique(self.tab[col]))
            else:
                lo = float(self.tab[col].min())
                hi = float(self.tab[col].max())
                is_int = self.tab[col].dtype.kind in ("i", "u")
                self.cont_range[i] = (lo, hi, is_int)

    def _proba(self, features: np.ndarray, cls: int) -> float:
        # model probability of class `cls` (same encoding as the PPO env)
        enc = self.env.encode_features(features)
        t = torch.tensor(enc, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            p = torch.softmax(self.env.model(t), dim=-1).squeeze().numpy()
        return float(p[cls])

    def _predict(self, features: np.ndarray) -> int:
        # predicted class for a decoded feature vector
        return int(self.env.generate_prediction(self.env.model, features))

    def _candidates(self, idx: int, current_value) -> List:
        # valid alternative values for feature `idx`, honoring constraints
        col = self.feature_order[idx]
        constraint = self.constraints.get(col)
        if constraint == "fixed":
            return []
        if idx in self.cat_idx:
            return [v for v in self.cat_values[idx] if v != current_value]
        lo, hi, is_int = self.cont_range[idx]
        grid = np.linspace(lo, hi, CONT_GRID)
        if constraint == "increase":
            grid = grid[grid > current_value]
        elif constraint == "decrease":
            grid = grid[grid < current_value]
        vals = []
        for v in grid:
            v = int(round(v)) if is_int else float(v)
            if v != current_value:
                vals.append(v)
        return vals

    def _best_value(self, features: np.ndarray, idx: int, target: int):
        # value of feature `idx` that maximizes P(target)
        best_val, best_p = None, -1.0
        cur = features[idx]
        for v in self._candidates(idx, cur):
            trial = features.copy()
            trial[idx] = v
            p = self._proba(trial, target)
            if p > best_p:
                best_p, best_val = p, v
        return best_val, best_p

    def _fine_tune(self, original: np.ndarray, cf: np.ndarray, target: int) -> np.ndarray:
        # shrink each changed continuous feature back toward the original, keeping the flip
        out = cf.copy()
        for idx in range(len(self.feature_order)):
            if idx in self.cat_idx or out[idx] == original[idx]:
                continue
            lo_val = float(original[idx])
            hi_val = float(out[idx])
            is_int = self.cont_range[idx][2]
            for _ in range(FINE_TUNE_STEPS):
                mid = (lo_val + hi_val) / 2.0
                mid_v = int(round(mid)) if is_int else mid
                trial = out.copy()
                trial[idx] = mid_v
                if self._predict(trial) == target:
                    hi_val = mid
                else:
                    lo_val = mid
            out[idx] = int(round(hi_val)) if is_int else hi_val
        return out

    def generate(self, original: np.ndarray) -> Tuple[Optional[np.ndarray], bool]:
        # greedily add the most helpful feature change until the prediction flips, then fine-tune
        original = original.copy()
        target = 1 - self._predict(original)  # binary tasks

        cf = original.copy()
        changed = set()
        for _ in range(min(MAX_FEATURES, len(self.feature_order))):
            best_idx, best_val, best_p = None, None, -1.0
            for idx in range(len(self.feature_order)):
                if idx in changed:
                    continue
                val, p = self._best_value(cf, idx, target)
                if val is not None and p > best_p:
                    best_idx, best_val, best_p = idx, val, p
            if best_idx is None:
                break
            cf[best_idx] = best_val
            changed.add(best_idx)
            if self._predict(cf) == target:
                return self._fine_tune(original, cf, target), True
        return None, False


def run_dataset(name: str, dataset_path: str, model_path: str,
                constraints: Optional[Dict[str, str]] = None) -> Dict:
    # run MACE on the first N_INSTANCES, write CSVs, and return the metrics
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    logger.info("=" * 70)
    logger.info("MACE on %s", name)

    model, label_encoders, scaler = load_classifier_with_preprocessing(dataset_path, model_path)
    env = PPOEnv(
        dataset_path=dataset_path, model=model, label_encoders=label_encoders,
        scaler=scaler, constraints=constraints or {}, use_random_sampling=False,
        max_steps=150, verbose=0,
    )
    mace = MACE(env, constraints=constraints)

    feature_cols = env.feature_order
    n = min(N_INSTANCES, len(env.tab_dataset))

    original_rows, cf_rows = [], []
    t0 = time.perf_counter()
    for i in range(n):
        original = env.tab_dataset.iloc[i].values[:-1].copy()
        cf, found = mace.generate(original)

        orow = {col: original[j] for j, col in enumerate(feature_cols)}
        orow["sample_id"] = i
        original_rows.append(orow)

        src = cf if found else original
        crow = {col: src[j] for j, col in enumerate(feature_cols)}
        crow["sample_id"] = i
        crow["counterfactual_found"] = 1 if found else 0
        cf_rows.append(crow)
    elapsed = time.perf_counter() - t0

    os.makedirs("data", exist_ok=True)
    cf_path = os.path.join("data", f"generated_counterfactuals_mace_{name}.csv")
    orig_path = os.path.join("data", f"generated_counterfactuals_mace_{name}_original.csv")
    pd.DataFrame(cf_rows).to_csv(cf_path, index=False)
    pd.DataFrame(original_rows).to_csv(orig_path, index=False)

    coverage, distance, implausibility, sparsity, actionability, diversity = get_metrics(
        orig_path, cf_path, constraints or {}
    )
    logger.info(
        "%s | coverage=%.2f%% distance=%.2f sparsity=%.2f implausibility=%.2f time=%.2fs",
        name, coverage * 100, distance, sparsity, implausibility, elapsed,
    )
    return {
        "dataset": name, "coverage": round(coverage * 100, 2), "distance": round(distance, 2),
        "sparsity": round(sparsity, 2), "implausibility": round(implausibility, 2),
        "actionability": round(actionability, 2), "time_seconds": round(elapsed, 2),
    }


def main():
    # run MACE on all datasets (or a --datasets subset) and save mace_results.csv
    parser = argparse.ArgumentParser(description="Run MACE on the benchmark datasets")
    parser.add_argument("--datasets", nargs="*", default=None,
                        help="subset of dataset names to run (default: all)")
    args = parser.parse_args()

    selected = DATASETS
    if args.datasets:
        selected = [d for d in DATASETS if d[0] in args.datasets]

    results = []
    for name, dpath, mpath in selected:
        try:
            results.append(run_dataset(name, dpath, mpath, constraints={}))
        except Exception as e:
            logger.exception("MACE failed on %s: %s", name, e)
            results.append({"dataset": name, "error": str(e)})

    df = pd.DataFrame(results)
    out = os.path.join("data", "mace_results.csv")
    df.to_csv(out, index=False)
    logger.info("\n%s", df.to_string(index=False))
    logger.info("Saved -> %s", out)


if __name__ == "__main__":
    main()
