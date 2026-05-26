# Counterfactual Generation in Tabular Data via Reinforcement Learning

Code and data to reproduce the experiments in *"Counterfactual Generation in Tabular
Data via Reinforcement Learning with a Custom Policy."* The framework generates
counterfactual explanations for tabular classifiers with Proximal Policy Optimization
(PPO), using either a standard policy (**PPO-Standard**) or a task-specific
Actor–Critic policy (**PPO-Custom**), and compares them against CERTIFAI, DiCE, GRPO,
and MACE.

## Requirements

```bash
pip install -r requirements.txt   # torch, stable-baselines3, gym, scikit-learn, pandas, numpy
pip install dice-ml                # only needed to (re)run the DiCE baseline
```
Tested with Python 3.10.

## Layout

```
run_mace.py                     # MACE baseline (clean-room reimpl. of Yang et al. 2022) + metrics
run_timing.py                   # generation-runtime measurement (PPO/MACE measured; CERTIFAI/DiCE from comparison_*.csv)
compute_composite.py            # composite score table (recomputed, 6 methods)
benchmark_with_custom_policy.py # run/evaluate PPO-Standard vs PPO-Custom on all datasets

PPO_train_custom.py             # PPO training + counterfactual generation pipeline
CounterfactualPolicy.py         # custom Actor-Critic policy (encoder + change tracker + attention + masking)
PPO_env.py                      # Gym environment (observation, actions, reward) + DatasetHandler
PPO_MCTS.py                     # optional MCTS action selection (pipeline dependency)
GRPO_train.py / GRPO_env.py     # GRPO baseline
CERTIFAI/                       # CERTIFAI baseline (genetic search)
Classifier_model.py             # black-box MLP classifier (train/load)
Generate_models.py              # trains the per-dataset classifiers
utils.py / KPIs.py / closest_samples.py  # metrics (coverage, distance, sparsity, implausibility, ...)

data/                           # the four datasets: adult, bank, breast_cancer, diabetes
classification_models/          # pre-trained classifiers (+ encoders/scalers)
ppo_models/                     # pre-trained PPO policies: ppo_<ds>_final.zip (standard), ppo_<ds>_custom_final.zip (custom)
comparison_*.csv                # recorded CERTIFAI/DiCE runtimes used by run_timing.py
```

## Reproducing the results

All scripts evaluate the first 100 instances per dataset, using the pre-trained
classifiers in `classification_models/` and the same metric implementation
(`utils.get_metrics`), so differences reflect the methods, not the harness.

```bash
# MACE metrics on all four datasets    -> data/mace_results.csv
python run_mace.py

# PPO-Standard vs PPO-Custom            -> per-dataset metrics + runtime
python benchmark_with_custom_policy.py --policy both

# Generation runtime (runtime table)   -> data/runtime_results.csv
python run_timing.py                    # set TIME_GRPO=1 to also time GRPO (slow)

# Composite scores (composite table)    -> data/composite_scores.csv
python compute_composite.py
```

To retrain the classifiers from scratch, run `python Generate_models.py`; to retrain
the PPO policies, set `TRAINING_MODE = "new"` in the `Config` class of
`PPO_train_custom.py`.

## Notes

- MACE is a faithful reimplementation of the original four-stage pipeline (the
  authors' code is not compatible with these PyTorch classifiers). All methods query
  the same black-box model and are scored with the same metric code.
- Distances use L1 over the original feature space (a categorical change counts as 1);
  implausibility is the distance to the nearest real instance.
