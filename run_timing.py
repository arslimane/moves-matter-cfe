# Measure counterfactual-generation runtime per method per dataset.
import os
import re
import time
import logging
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger("timing")
logger.setLevel(logging.INFO)

N_INSTANCES = 100
INDICES = list(range(N_INSTANCES))
DATASETS = [
    ("breast_cancer", "data/breast_cancer.csv", "classification_models/breast_cancer_model.pt"),
    ("diabetes",      "data/diabetes.csv",      "classification_models/diabetes_model.pt"),
    ("adult",         "data/adult.csv",         "classification_models/adult_model.pt"),
    ("bank",          "data/bank.csv",          "classification_models/bank_model.pt"),
]


def _parse_time(s: str):
    # parse "1m31s" / "48s" / "14.2s" into seconds
    if s is None:
        return None
    s = str(s).strip().lower()
    if not s or s in ("x", "nan", "-"):
        return None
    m = re.match(r"(?:(\d+)m)?\s*([\d.]+)s?$", s)
    if not m:
        try:
            return float(s)
        except ValueError:
            return None
    mins = int(m.group(1)) if m.group(1) else 0
    secs = float(m.group(2)) if m.group(2) else 0.0
    return mins * 60 + secs


def time_ppo(name, dataset_path, model_path, use_custom):
    # load a pretrained PPO policy and time generation over N_INSTANCES
    from PPO_train_custom import train_ppo_for_counterfactuals, generate_counterfactuals, Config
    ppo_model, env = train_ppo_for_counterfactuals(
        dataset_path=dataset_path, model_path=model_path,
        total_timesteps=Config.TOTAL_TIMESTEPS, mode="load",
        constraints={}, verbose=0, use_custom_policy=use_custom,
    )
    save_path = os.path.join("data", f"timing_ppo_{'custom' if use_custom else 'standard'}_{name}.csv")
    t0 = time.perf_counter()
    generate_counterfactuals(
        ppo_model=ppo_model, env=env, dataset_path=dataset_path, save_path=save_path,
        specific_indices=INDICES, max_steps_per_sample=Config.MAX_STEPS_PER_SAMPLE,
        use_mcts=False, verbose=0,
    )
    return time.perf_counter() - t0


def time_mace(name, dataset_path, model_path):
    # time MACE (run_mace reports its own elapsed seconds)
    from run_mace import run_dataset
    return run_dataset(name, dataset_path, model_path, constraints={}).get("time_seconds")


def time_grpo(name, dataset_path, model_path):
    # train a small GRPO policy then time its generation
    from GRPO_train import (GRPOTrainer, generate_counterfactuals as grpo_generate, Config as GConfig)
    from GRPO_env import GRPOEnv
    from Classifier_model import load_classifier_with_preprocessing
    model, label_encoders, scaler = load_classifier_with_preprocessing(dataset_path, model_path)
    env = GRPOEnv(dataset_path=dataset_path, model=model, label_encoders=label_encoders,
                  scaler=scaler, constraints={}, use_random_sampling=True, max_steps=150, verbose=0)
    trainer = GRPOTrainer(env, verbose=0)
    trainer.train(total_iterations=GConfig.GRPO_TOTAL_ITERATIONS)
    save_path = os.path.join("data", f"timing_grpo_{name}.csv")
    t0 = time.perf_counter()
    grpo_generate(trainer=trainer, env=env, dataset_path=dataset_path, save_path=save_path,
                  specific_indices=INDICES, verbose=0)
    return time.perf_counter() - t0


def recorded_baseline_times():
    # read CERTIFAI/DiCE times already recorded in comparison_<dataset>.csv
    out = {}
    for name in ("breast_cancer", "diabetes", "adult"):
        path = f"comparison_{name}.csv"
        if not os.path.exists(path):
            continue
        for _, row in pd.read_csv(path).iterrows():
            mdl = str(row.get("Model", "")).strip().upper()
            t = _parse_time(row.get("Time"))
            if t is None:
                continue
            if mdl == "CERTIFAI":
                out[("CERTIFAI", name)] = t
            elif mdl == "DICE":
                out[("DiCE", name)] = t
    return out


def main():
    # time PPO/MACE (and optionally GRPO), add recorded baselines, save the matrix
    records = []
    for name, dpath, mpath in DATASETS:
        for use_custom, method in ((True, "PPO-Custom"), (False, "PPO-Standard")):
            try:
                t = time_ppo(name, dpath, mpath, use_custom)
                logger.info("%s on %s: %.2fs", method, name, t)
                records.append((method, name, round(t, 2), "measured"))
            except Exception as e:
                logger.warning("%s on %s failed: %s", method, name, e)
        try:
            t = time_mace(name, dpath, mpath)
            logger.info("MACE on %s: %.2fs", name, t)
            records.append(("MACE", name, round(t, 2), "measured"))
        except Exception as e:
            logger.warning("MACE on %s failed: %s", name, e)
        if os.environ.get("TIME_GRPO") == "1":  # GRPO is slow; opt-in
            try:
                t = time_grpo(name, dpath, mpath)
                logger.info("GRPO on %s: %.2fs", name, t)
                records.append(("GRPO", name, round(t, 2), "measured"))
            except Exception as e:
                logger.warning("GRPO on %s failed: %s", name, e)

    for (method, name), t in recorded_baseline_times().items():
        records.append((method, name, round(t, 2), "recorded"))

    df = pd.DataFrame(records, columns=["method", "dataset", "seconds", "source"])
    os.makedirs("data", exist_ok=True)
    df.to_csv(os.path.join("data", "runtime_results.csv"), index=False)

    pivot = df.pivot_table(index="method", columns="dataset", values="seconds", aggfunc="first")
    pivot = pivot.reindex(columns=[d[0] for d in DATASETS if d[0] in pivot.columns])
    print(pivot.to_string())
    print("\nSaved -> data/runtime_results.csv")


if __name__ == "__main__":
    main()
