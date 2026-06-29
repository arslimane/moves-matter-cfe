# A2C baseline: train SB3 A2C on the same env, then generate + score CFs.
import argparse
import logging
import os
import time
import warnings

from stable_baselines3 import A2C

from Classifier_model import load_classifier_with_preprocessing
from PPO_env import PPOEnv
from PPO_train_custom import Config, generate_counterfactuals
from policies.kan_policy import KANActorCriticPolicy
from utils import get_metrics

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger("A2C")
logger.setLevel(logging.INFO)

A2C_TOTAL_TIMESTEPS = Config.TOTAL_TIMESTEPS  # same training budget as PPO for fairness

DATASETS = [
    ("breast_cancer", "data/breast_cancer.csv", "classification_models/breast_cancer_model.pt"),
    ("diabetes",      "data/diabetes.csv",      "classification_models/diabetes_model.pt"),
    ("adult",         "data/adult.csv",         "classification_models/adult_model.pt"),
    ("bank",          "data/bank.csv",          "classification_models/bank_model.pt"),
]


def train_a2c(env, total_timesteps, save_path):
    # train an SB3 A2C agent on the given env, save and return it
    model = A2C(
        KANActorCriticPolicy, env,
        learning_rate=Config.LEARNING_RATE_NEW,
        n_steps=5,                # A2C default; updates more frequently than PPO
        gamma=Config.GAMMA,
        gae_lambda=Config.GAE_LAMBDA,
        ent_coef=Config.ENT_COEF,
        vf_coef=Config.VF_COEF,
        max_grad_norm=Config.MAX_GRAD_NORM,
        verbose=0,
    )
    model.learn(total_timesteps=total_timesteps)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    model.save(save_path)
    return model


def run_dataset(name, dataset_path, model_path, total_timesteps=A2C_TOTAL_TIMESTEPS,
                indices=None, constraints=None):
    # full pipeline: load classifier, train A2C, generate CFs, compute metrics
    constraints = constraints or {}
    indices = indices or list(range(100))
    logger.info("=" * 60)
    logger.info("A2C on %s (timesteps=%d)", name, total_timesteps)

    classifier, label_encoders, scaler = load_classifier_with_preprocessing(dataset_path, model_path)
    env = PPOEnv(dataset_path=dataset_path, model=classifier,
                 label_encoders=label_encoders, scaler=scaler,
                 constraints=constraints, use_random_sampling=True,
                 max_steps=Config.MAX_STEPS_PER_SAMPLE, verbose=0,
                 reward_config=Config.REWARD_CONFIG)

    model_save = os.path.join("a2c_models", f"a2c_{name}_final.zip")
    t0 = time.perf_counter()
    a2c_model = train_a2c(env, total_timesteps, model_save)
    train_time = time.perf_counter() - t0

    save_path = os.path.join("data", f"generated_counterfactuals_a2c_{name}.csv")
    t0 = time.perf_counter()
    generate_counterfactuals(
        ppo_model=a2c_model, env=env, dataset_path=dataset_path, save_path=save_path,
        specific_indices=indices, max_steps_per_sample=Config.MAX_STEPS_PER_SAMPLE,
        use_mcts=False, verbose=0,
    )
    gen_time = time.perf_counter() - t0

    orig_csv = f"{os.path.splitext(save_path)[0]}_original.csv"
    coverage, distance, implausibility, sparsity, actionability, diversity = get_metrics(
        orig_csv, save_path, constraints)
    logger.info("%s | coverage=%.2f%% distance=%.2f sparsity=%.2f implausibility=%.2f "
                "train=%.1fs gen=%.2fs",
                name, coverage * 100, distance, sparsity, implausibility,
                train_time, gen_time)
    return {"dataset": name, "coverage": round(coverage * 100, 2),
            "distance": round(distance, 2), "sparsity": round(sparsity, 2),
            "implausibility": round(implausibility, 2),
            "actionability": round(actionability, 2),
            "train_time_seconds": round(train_time, 2),
            "gen_time_seconds": round(gen_time, 2)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="*", default=None)
    parser.add_argument("--timesteps", type=int, default=A2C_TOTAL_TIMESTEPS)
    args = parser.parse_args()
    selected = [d for d in DATASETS if (not args.datasets or d[0] in args.datasets)]
    import pandas as pd
    rows = []
    for name, dpath, mpath in selected:
        try:
            rows.append(run_dataset(name, dpath, mpath, total_timesteps=args.timesteps))
        except Exception as e:
            logger.exception("A2C failed on %s: %s", name, e)
            rows.append({"dataset": name, "error": str(e)})
    df = pd.DataFrame(rows)
    out = os.path.join("data", "a2c_results.csv")
    df.to_csv(out, index=False)
    print(df.to_string(index=False))
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
