# RGCF: Reinforcement Learning over a Data-Driven Action Space for Counterfactual Explanations

Code for the paper *RGCF: Reinforcement Learning over a Data-Driven Action Space
for Counterfactual Explanations*.

We recast counterfactual generation as reinforcement learning over a **data-driven
action space (RGCF)**: each feature may only take values *observed in the data*,
exposed as a compact set of *(feature, value)* moves, scored by a single reward over
validity, proximity, sparsity, and plausibility. Five standard policies (PPO, A2C,
DQN, Double-DQN, GRPO) are trained to navigate this space (**RGCF-RL**) and compared
against MACE, DiCE, CERTIFAI, and the same policies on a generic increment/decrement
action space, all on the same classifiers with one shared metric.

## Repository layout

```
mace_compare/                 the method and the unified benchmark
  our_method.py               RGCF: the data-driven action space + reward
  rgcf_env.py                 RGCFEnv: the MDP (action space, reward, curriculum, stagnation)
  methods_rl.py               RGCF-RL drivers (PPO/A2C/DQN/Double-DQN/GRPO) + budget-aware
                              generation/refinement, and the generic-action-space RL baselines
  methods_extra.py            DiCE and CERTIFAI baselines
  generic_task.py             CSV-backed task for German/Bank/Diabetes (also builds a MACE dataset)
  bridge.py                   bridge to the MACE library (datasets, sklearn models, metric)
  compare.py                  runs the benchmark, writes _results/compare_summary.csv
  make_table.py               pretty-prints the result tables
CounterFactualExplanations_clean/   generic increment/decrement RL env (PPOEnv) and the GRPO trainer
mace/                         the reference MACE library (third party; see note below)
```

## Install

```bash
python -m venv .venv && source .venv/Scripts/activate   # or .venv/bin/activate
pip install -r requirements.txt
```

`PySMT` + `z3-solver` are only needed for the MACE baseline.

### MACE dependency

`mace/` is the reference MACE implementation
(<https://github.com/charmlab/mace>), included so the SMT baseline and its
bundled datasets (Adult, Credit, COMPAS) are reproducible. It is third-party
software under its own license. The German, Bank, and Diabetes CSVs used by
`GenericTask` live under `CounterFactualExplanations_PPO_MCTS/data/`.

## Reproduce the results

Run the full benchmark over the six datasets and all methods
(MACE runs on tree/forest only; its MLP encoding does not terminate):

```bash
cd mace_compare
bash run_full_benchmark.sh
```

or a single setting directly:

```bash
RL_TIMESTEPS=20000 python compare.py -d german -m tree forest mlp \
  --methods rgcfrl_ppo mace dice -n 20
```

Results are written to `mace_compare/_results/compare_summary.csv` (per-method
coverage, distance, sparsity, plausibility, generation and training time).
`python make_table.py` prints them as tables.

## Method entry points

- `mace_compare/rgcf_env.py` — `RGCFEnv`: the action space, reward, coverage-aware
  curriculum (`difficulty`, `set_pool`), and stagnation penalty.
- `mace_compare/methods_rl.py` — `run_rgcfrl` / `run_rgcfrl_grpo`: curriculum-phased
  training and budget-aware generation with policy-guided refinement.
- `mace_compare/our_method.py` — `RGCF`: the data-driven candidate sets and the reward.

## License

The code in `mace_compare/` and `CounterFactualExplanations_clean/` is released for
research use. `mace/` retains its original third-party license.
