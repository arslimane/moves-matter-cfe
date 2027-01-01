# Moves Matter: Data-Driven Action Spaces for Model-Agnostic Counterfactual Explanations

Code and results for the IJCAI-27 submission of the same name.

The paper holds the optimizer fixed and varies the **action space** of black-box counterfactual
search (increments, uniform grids, values observed in the training data). On the observed-value
action space it evaluates **RGCF-Search**, a training-free nearest-first scan with boundary
refinement, a two-feature extension of the scan, and **RGCF-RL**, five standard policies (PPO, A2C,
DQN, DQN-T, a GRPO variant) followed by the same refinement. Baselines: MACE and OCEAN (exact), NICE,
DiCE, CERTIFAI, CFRL and the same policies on a generic increment action space.

Seven datasets (Adult, Credit, COMPAS, German, Bank, Diabetes, HELOC) and six model classes
(decision tree, random forests with 10 and 100 trees, XGBoost, two MLPs).

## Layout

```
mace_compare/                  method, benchmark and analysis
  our_method.py                RGCF-Search: observed-value action space, scan, sparsify, refine
  value_sources.py             action-space ablation (increments, grids, observed values)
  rgcf_env.py, methods_rl.py   RGCF-RL environment and policy drivers; generic-space policies
  methods_extra.py             DiCE, CERTIFAI, NICE, CFRL baselines
  exact_runner.py, ocean_server.py   MACE and OCEAN (CP-SAT) wrappers
  compare.py                   runs one benchmark setting, writes per-sample results
  stats.py                     regret, Wilcoxon-Holm, Friedman-Nemenyi, break-even
  optimality_gap.py            exact single-feature optimum on tree ensembles
  pair_scan.py                 two-feature observed-value scan
  apply_validity.py            re-checks every stored counterfactual on the model
  make_paper_assets.py         all tables, figures and numbers of the paper
  _results_ijcai/parts/        per-setting result CSVs; run_*.sh are the exact commands used
  tests/                       unit tests (pytest)
CounterFactualExplanations_clean/   generic increment environment and the GRPO trainer
mace/                          reference MACE implementation (third party, own license)
```

## Install

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r mace_compare/requirements_ijcai.txt
```

OCEAN runs in its own environment (`oceanpy`, OR-Tools CP-SAT); see `mace_compare/ocean_server.py`.

## Reproduce

One setting:

```bash
cd mace_compare
python compare.py -d adult -m forest --methods our mace ocean rgcfrl_ppo -n 100 -o _results_ijcai/parts/example
```

The full sweep is the sequence of `_results_ijcai/run_*.sh` scripts (set `REPO` to the repository
root). Tables and figures:

```bash
python apply_validity.py <merged>/compare_per_sample.csv <merged>/compare_per_sample.csv
python make_paper_assets.py --results <merged> --out <paper dir>
```

where `<merged>` holds the concatenated `parts/*/compare_per_sample.csv` (last row per
method, dataset, model, seed and sample), plus `optimality_gap.csv` and `pair_scan.csv`.

Tests: `cd mace_compare && python -m pytest -q tests`.

## License

Code in `mace_compare/` and `CounterFactualExplanations_clean/` is released for research use.
`mace/` keeps its original license.
