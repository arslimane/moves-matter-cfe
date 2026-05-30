# Counterfactual Generation in Tabular Data via Reinforcement Learning

Counterfactual explanations for tabular classifiers, framed as a discrete-action RL
problem. The black-box classifier is a **FastKAN** (Kolmogorov–Arnold) network, the
reward is a **parameterized weighting** of every counterfactual desideratum, and the
benchmark includes a broad set of methods:

- **RL policies** (same env, same reward, only the algorithm changes):
  - PPO-Standard (vanilla SB3 MLP policy)
  - PPO-Custom (task-specific Actor–Critic policy with change tracker + attention + action masking)
  - A2C, DQN, Double-DQN, GRPO
- **Baselines:** MACE (Yang et al., clean-room reimplementation), CERTIFAI, DiCE.

## Requirements

```bash
pip install -r requirements.txt
# FastKAN is installed from GitHub (not on PyPI):
pip install git+https://github.com/ZiyaoLi/fast-kan.git
# DiCE is only needed to re-run the DiCE baseline:
pip install dice-ml
```
Tested with Python 3.10.

## Layout

```
run_mace.py / run_a2c.py / run_dqn.py / run_double_dqn.py     # baseline runners
benchmark_with_custom_policy.py                                # PPO-Standard vs PPO-Custom
compute_composite.py                                           # composite score table
run_timing.py                                                  # generation-runtime matrix
run_full_sweep.py                                              # orchestrate everything

PPO_train_custom.py                                            # PPO training + CF generation
CounterfactualPolicy.py                                        # custom Actor-Critic policy
PPO_env.py                                                     # env + parameterized RewardConfig + KDTree plausibility
PPO_MCTS.py                                                    # optional MCTS (pipeline dep)
GRPO_train.py / GRPO_env.py                                    # GRPO baseline
policies/double_dqn.py                                         # Double-DQN subclass of SB3 DQN
CERTIFAI/                                                      # CERTIFAI (genetic)
Classifier_model.py                                            # FastKAN classifier (train/load)
train_fastkan_classifiers.py                                   # trains classifiers per dataset
utils.py / KPIs.py / closest_samples.py                        # metrics

data/                                                          # adult, bank, breast_cancer, diabetes
classification_models/                                         # FastKAN classifiers (.pt + encoders/scaler)
ppo_models/, a2c_models/, dqn_models/, double_dqn_models/      # trained RL policies
comparison_*.csv                                               # legacy CERTIFAI/DiCE runtimes
```

## RewardConfig: the parameterized reward

`PPO_env.RewardConfig` exposes one weight per counterfactual property; the default
prioritisation is validity > proximity ≈ sparsity > plausibility ≈ confidence:

```python
RewardConfig(
    w_success=100.0,        # validity (the dominant term)
    w_proximity=10.0,       # 1 - distance / max_distance
    w_sparsity=10.0,        # 1 - n_changed / num_features
    w_plausibility=5.0,     # 1 - dist-to-nearest-real / scale
    w_confidence=5.0,       # P(target) after the flip
    w_progress=10.0,        # pre-flip shaping
)
```

All four terms are min-max-normalised against the dataset (the env precomputes the
scales), so the weights are interpretable across datasets. Both PPO variants and
every new method (A2C, DQN, Double-DQN) share the same `Config.REWARD_CONFIG`, so
any difference between them is attributable to the algorithm / policy architecture,
not the reward.

Plausibility is computed by a `sklearn.neighbors.KDTree` built once over the
encoded training set; per-step lookup is O(log N).

## Reproducing the results

```bash
# 1. Train FastKAN classifiers for every dataset (or pass --datasets <name>)
python train_fastkan_classifiers.py

# 2. Train + generate + score every RL method on every dataset, then re-run MACE
python run_full_sweep.py
# (writes data/<method>_results.csv per method)

# 3. Per-method composite + runtime
python compute_composite.py    # -> data/composite_scores.csv
python run_timing.py           # -> data/runtime_results.csv
```

Each runner accepts `--datasets <subset>` so you can iterate on a single dataset.

## Notes

- MACE is a faithful reimplementation of the original four-stage pipeline. All
  methods query the same FastKAN classifier and are scored with the same metric
  code, so differences reflect the methods, not the harness.
- DDPG, TD3, and MAPPO are deliberately out of scope here (continuous-action /
  multi-agent — incompatible with this discrete single-agent env). This is noted
  in the paper's scope paragraph rather than worked around.
- Each evaluation uses the first 100 instances of each dataset.
