# MACE integration notes

This is the genuine **charmlab/mace** library (Yang et al., *MACE: Model-Agnostic
Counterfactual Explanations*), cloned from https://github.com/charmlab/mace and
used as-is. Nothing from the paper was re-implemented by hand — counterfactuals
are produced by the library's own SMT pipeline
(`loadData` → `loadModel` → `generateSATExplanations.genExp`, solved with z3).

## How MACE works (and why it uses its own models)

MACE compiles a trained **sklearn** model into a logical (SMT) formula and uses
the z3 solver to find the provably-nearest counterfactual. It only supports
sklearn `lr` / `mlp` / `tree` / `forest` (see `modelConversion.py`). It cannot
consume a PyTorch model. We therefore run MACE on **its own bundled datasets and
its own sklearn models** — the setup the library is designed for — so the
comparison uses the correct models for this method.

- Datasets (bundled in `_data_main/`): `adult`, `credit`, `compass`, `german`.
- Models: trained on the fly by `loadModel.loadModelForDataset` (sklearn).

## Setup performed

```
pip install "pysmt>=0.9.5" z3-solver graphviz
```

z3 is provided by the `z3-solver` pip wheel (no `pysmt-install` step needed).

## Compatibility fixes applied (Python 3.10 / modern pandas)

The library was pinned to 2019-era deps. Three minimal fixes were needed to run
under Python 3.10 + pandas 2.x (no algorithmic change):

1. `utils.py` — `collections.Hashable` → shim to `collections.abc.Hashable`.
2. `_data_main/process_credit_data.py` — `Series.between(..., inclusive=True)`
   → `inclusive='both'` (pandas changed the arg from bool to string).

## Running

The library's own CLI (writes to `_experiments/`):

```
python batchTest.py -d adult -m tree -n one_norm -a MACE_eps_1e-3 -b 0 -s 1
```

Aggregated benchmark runner (writes `mace_results.csv` + `mace_per_sample.csv`):

```
python run_mace_benchmark.py -d adult credit compass -m tree forest -n one_norm -a MACE_eps_1e-3 -s 10
```

`run_mace_benchmark.py` is pure orchestration over the library's own entry
points; it reports the metrics MACE itself produces: coverage (fraction of
factuals for which a verified CFE was found), mean normalized counterfactual
distance, and mean solve time.

## Notes on model classes

- `tree`, `forest`, `lr` solve reliably and quickly.
- `mlp` is supported but SMT solving over a neural net is very slow and can be
  impractical on the larger one-hot datasets (e.g. adult).
- `loadModel.py` enforces `train_accuracy > 0.70`; weak model/dataset
  combinations (e.g. `lr`/`mlp` on `compass`) intentionally raise an assertion.
