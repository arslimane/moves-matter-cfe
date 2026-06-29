# DQN baseline (SB3): train DQN on the same env, generate + score CFs.
import argparse
import logging
import os
import time
import warnings

from stable_baselines3 import DQN

from Classifier_model import load_classifier_with_preprocessing
from PPO_env import PPOEnv
from PPO_train_custom import Config, generate_counterfactuals
from policies.kan_dqn import KANDQNPolicy
from utils import get_metrics

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger("DQN")
logger.setLevel(logging.INFO)

TOTAL_TIMESTEPS = Config.TOTAL_TIMESTEPS

DATASETS = [
    ("breast_cancer", "data/breast_cancer.csv", "classification_models/breast_cancer_model.pt"),
    ("diabetes",      "data/diabetes.csv",      "classification_models/diabetes_model.pt"),
    ("adult",         "data/adult.csv",         "classification_models/adult_model.pt"),
    ("bank",          "data/bank.csv",          "classification_models/bank_model.pt"),
]


def make_dqn(env):
    # SB3 DQN with discrete-action defaults adapted to this env
    return DQN(
        KANDQNPolicy, env,
        learning_rate=Config.LEARNING_RATE_NEW,
        buffer_size=50_000,
        learning_starts=1_000,
        batch_size=64,
        gamma=Config.GAMMA,
        train_freq=4,
        target_update_interval=1_000,
        exploration_fraction=0.2,
        exploration_final_eps=0.05,
        max_grad_norm=Config.MAX_GRAD_NORM,
        verbose=0,
    )


def run_dataset(name, dataset_path, model_path, total_timesteps=TOTAL_TIMESTEPS,
                indices=None, constraints=None, ModelCls=None, save_subdir="dqn_models",
                method_name="DQN"):
    # full pipeline; `ModelCls` lets Double-DQN reuse this driver
    constraints = constraints or {}
    indices = indices or list(range(100))
    ModelCls = ModelCls or make_dqn

    logger.info("=" * 60)
    logger.info("%s on %s (timesteps=%d)", method_name, name, total_timesteps)

    classifier, label_encoders, scaler = load_classifier_with_preprocessing(dataset_path, model_path)
    env = PPOEnv(dataset_path=dataset_path, model=classifier,
                 label_encoders=label_encoders, scaler=scaler,
                 constraints=constraints, use_random_sampling=True,
                 max_steps=Config.MAX_STEPS_PER_SAMPLE, verbose=0,
                 reward_config=Config.REWARD_CONFIG)

    save_path = os.path.join(save_subdir, f"{method_name.lower().replace('-', '_')}_{name}_final.zip")
    os.makedirs(save_subdir, exist_ok=True)
    t0 = time.perf_counter()
    model = ModelCls(env)
    model.learn(total_timesteps=total_timesteps)
    model.save(save_path)
    train_time = time.perf_counter() - t0

    cf_path = os.path.join("data", f"generated_counterfactuals_{method_name.lower().replace('-', '_')}_{name}.csv")
    t0 = time.perf_counter()
    generate_counterfactuals(
        ppo_model=model, env=env, dataset_path=dataset_path, save_path=cf_path,
        specific_indices=indices, max_steps_per_sample=Config.MAX_STEPS_PER_SAMPLE,
        use_mcts=False, verbose=0,
    )
    gen_time = time.perf_counter() - t0

    orig_csv = f"{os.path.splitext(cf_path)[0]}_original.csv"
    cov, dist, impl, spars, act, div = get_metrics(orig_csv, cf_path, constraints)
    logger.info("%s | coverage=%.2f%% distance=%.2f sparsity=%.2f implausibility=%.2f "
                "train=%.1fs gen=%.2fs",
                method_name, cov * 100, dist, spars, impl, train_time, gen_time)
    return {"dataset": name, "coverage": round(cov * 100, 2),
            "distance": round(dist, 2), "sparsity": round(spars, 2),
            "implausibility": round(impl, 2), "actionability": round(act, 2),
            "train_time_seconds": round(train_time, 2),
            "gen_time_seconds": round(gen_time, 2)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="*", default=None)
    parser.add_argument("--timesteps", type=int, default=TOTAL_TIMESTEPS)
    args = parser.parse_args()
    selected = [d for d in DATASETS if (not args.datasets or d[0] in args.datasets)]
    import pandas as pd
    rows = []
    for name, dpath, mpath in selected:
        try:
            rows.append(run_dataset(name, dpath, mpath, total_timesteps=args.timesteps))
        except Exception as e:
            logger.exception("DQN failed on %s: %s", name, e)
            rows.append({"dataset": name, "error": str(e)})
    df = pd.DataFrame(rows)
    out = os.path.join("data", "dqn_results.csv")
    df.to_csv(out, index=False)
    print(df.to_string(index=False))
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
