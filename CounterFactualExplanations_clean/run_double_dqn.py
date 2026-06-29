# Double-DQN baseline: reuses run_dqn's driver with the DoubleDQN model class.
import argparse
import logging
import os

from PPO_train_custom import Config
from policies.double_dqn import DoubleDQN
from policies.kan_dqn import KANDQNPolicy
from run_dqn import DATASETS, run_dataset

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger("Double-DQN")
logger.setLevel(logging.INFO)

TOTAL_TIMESTEPS = Config.TOTAL_TIMESTEPS


def make_double_dqn(env):
    # same hyperparameters as DQN; only the target computation differs
    return DoubleDQN(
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
            rows.append(run_dataset(name, dpath, mpath, total_timesteps=args.timesteps,
                                    ModelCls=make_double_dqn,
                                    save_subdir="double_dqn_models",
                                    method_name="Double-DQN"))
        except Exception as e:
            logger.exception("Double-DQN failed on %s: %s", name, e)
            rows.append({"dataset": name, "error": str(e)})
    df = pd.DataFrame(rows)
    out = os.path.join("data", "double_dqn_results.csv")
    df.to_csv(out, index=False)
    print(df.to_string(index=False))
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
