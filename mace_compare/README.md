                            # MACE comparison harness

Compares **our method** against **MACE** and other counterfactual (CF) methods on
**MACE's own datasets and sklearn models**, scoring every method with the **same**
metric (MACE's normalized one-norm distance) on the **same** factual samples.

## Why this setup

MACE compiles a model into an SMT formula and solves it with z3. It therefore
only works on sklearn `lr/mlp/tree/forest`, is slow, and is infeasible for MLP on
large data. To compare fairly we run everything on MACE's tree/forest models
(non-hot: one column per feature) using the genuine MACE library for the MACE
rows. See `../mace/INTEGRATION_NOTES.md`.

## Our method — RGCF (Reward-Guided CounterFactuals)

`our_method.py`. A simple, **model-agnostic** search that only queries
`predict_proba`, optimizing one tunable **reward** combining CF properties:

```
reward = w_valid·validity − w_prox·distance − w_spars·sparsity − w_plaus·implausibility
```

Guided local search makes **data-driven** moves (toward observed opposite-class
values → stays on the manifold), then a **sparsify** pass reverts unneeded changes
and a **refine** pass shrinks each changed feature back toward the factual while
the flip holds. This directly answers MACE's limitations:

| MACE limitation | RGCF |
|---|---|
| white-box only (SMT per model type) | black-box (`predict_proba`), any model |
| slow (z3; MLP infeasible) | no solver, ~0.05 s/sample |
| single objective (distance) under hard constraints | one tunable reward over all properties |

The same reward is also optimized by RL **policies** (PPO/A2C/DQN/DoubleDQN via
the project's `PPOEnv`, whose reward encodes the same terms) and **GRPO**.

## Methods compared

`our`, `mace`, `dice`, `certifai`, `ppo`, `a2c`, `dqn`, `ddqn`, `grpo`.

## Run

```bash
# all model-agnostic methods on tree models, 20 factuals
python compare.py -d adult credit compass german -m tree --methods our mace dice certifai -n 20

# include the RL policies + GRPO (RL training budget via env var)
RL_TIMESTEPS=15000 python compare.py -d adult -m tree forest \
  --methods our mace dice certifai ppo a2c dqn ddqn grpo -n 20
```

Outputs (incremental — each run merges into the same files):
- `_results/compare_per_sample.csv` — one row per (method, dataset, model, factual)
- `_results/compare_summary.csv` — coverage %, mean distance, mean sparsity, mean time

## Files

- `bridge.py` — loads MACE dataset+sklearn model, wraps it as a black box, exposes
  the shared MACE distance metric and the factual population.
- `our_method.py` — RGCF.
- `methods_extra.py` — CERTIFAI, DiCE drivers.
- `methods_rl.py` — PPO/A2C/DQN/DoubleDQN (SB3 + gymnasium adapter) and GRPO.
- `compare.py` — orchestration + aggregation.
