# Measure counterfactual-generation runtime per method per dataset.
import logging
import os
import re
import time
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


def _parse_time(s):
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


def _make_env(dataset_path, model_path):
    from Classifier_model import load_classifier_with_preprocessing
    from PPO_env import PPOEnv
    from PPO_train_custom import Config
    classifier, label_encoders, scaler = load_classifier_with_preprocessing(dataset_path, model_path)
    return PPOEnv(dataset_path=dataset_path, model=classifier,
                  label_encoders=label_encoders, scaler=scaler,
                  constraints={}, use_random_sampling=False,
                  max_steps=Config.MAX_STEPS_PER_SAMPLE, verbose=0,
                  reward_config=Config.REWARD_CONFIG)


def _time_sb3(name, dataset_path, model_path, AlgoCls, save_zip, method_label):
    # load a pretrained SB3 model and time generation over N_INSTANCES
    from PPO_train_custom import generate_counterfactuals, Config
    env = _make_env(dataset_path, model_path)
    model = AlgoCls.load(save_zip, env=env)
    save_csv = os.path.join("data", f"timing_{method_label.lower().replace('-', '_')}_{name}.csv")
    t0 = time.perf_counter()
    generate_counterfactuals(
        ppo_model=model, env=env, dataset_path=dataset_path, save_path=save_csv,
        specific_indices=INDICES, max_steps_per_sample=Config.MAX_STEPS_PER_SAMPLE,
        use_mcts=False, verbose=0,
    )
    return time.perf_counter() - t0


def time_ppo(name, dataset_path, model_path, use_custom):
    from PPO_train_custom import train_ppo_for_counterfactuals, generate_counterfactuals, Config
    ppo_model, env = train_ppo_for_counterfactuals(
        dataset_path=dataset_path, model_path=model_path,
        total_timesteps=Config.TOTAL_TIMESTEPS, mode="load",
        constraints={}, verbose=0, use_custom_policy=use_custom)
    save_csv = os.path.join("data", f"timing_ppo_{'custom' if use_custom else 'standard'}_{name}.csv")
    t0 = time.perf_counter()
    generate_counterfactuals(
        ppo_model=ppo_model, env=env, dataset_path=dataset_path, save_path=save_csv,
        specific_indices=INDICES, max_steps_per_sample=Config.MAX_STEPS_PER_SAMPLE,
        use_mcts=False, verbose=0,
    )
    return time.perf_counter() - t0


def time_a2c(name, dataset_path, model_path):
    from stable_baselines3 import A2C
    return _time_sb3(name, dataset_path, model_path, A2C,
                     f"a2c_models/a2c_{name}_final.zip", "A2C")


def time_dqn(name, dataset_path, model_path):
    from stable_baselines3 import DQN
    return _time_sb3(name, dataset_path, model_path, DQN,
                     f"dqn_models/dqn_{name}_final.zip", "DQN")


def time_double_dqn(name, dataset_path, model_path):
    from policies.double_dqn import DoubleDQN
    return _time_sb3(name, dataset_path, model_path, DoubleDQN,
                     f"double_dqn_models/double_dqn_{name}_final.zip", "Double-DQN")


def time_mace(name, dataset_path, model_path):
    from run_mace import run_dataset
    return run_dataset(name, dataset_path, model_path, constraints={}).get("time_seconds")


def recorded_baseline_times():
    # CERTIFAI/DiCE runtimes from older recorded measurements (no FastKAN reruns yet)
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
    records = []
    for name, dpath, mpath in DATASETS:
        for use_custom, label in ((True, "PPO-Custom"), (False, "PPO-Standard")):
            try:
                t = time_ppo(name, dpath, mpath, use_custom)
                logger.info("%s on %s: %.2fs", label, name, t)
                records.append((label, name, round(t, 2), "measured"))
            except Exception as e:
                logger.warning("%s on %s failed: %s", label, name, e)
        for label, fn in (("A2C", time_a2c), ("DQN", time_dqn),
                          ("Double-DQN", time_double_dqn), ("MACE", time_mace)):
            try:
                t = fn(name, dpath, mpath)
                logger.info("%s on %s: %.2fs", label, name, t)
                records.append((label, name, round(t, 2), "measured"))
            except Exception as e:
                logger.warning("%s on %s failed: %s", label, name, e)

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
