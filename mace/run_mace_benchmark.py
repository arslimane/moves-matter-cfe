"""
Thin runner around the genuine MACE library (charmlab/mace).

It does NOT reimplement MACE. It calls the library's own pipeline
(loadData -> loadModel -> generateSATExplanations.genExp) on MACE's own
bundled datasets and its own sklearn models, then aggregates the metrics that
MACE itself reports (coverage, normalized counterfactual distance, solve time).

Usage:
  python run_mace_benchmark.py -d adult credit compass -m tree forest lr -n one_norm -a MACE_eps_1e-3 -s 25
"""

import os
import sys
import time
import argparse

import numpy as np
import pandas as pd

# Make the library importable exactly like batchTest does.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "_data_main"))

import loadData
import loadModel
import generateSATExplanations
from batchTest import generateExplanations, getEpsilonInString  # genuine library entry points

from random import seed
RANDOM_SEED = 54321
seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


def run_one(dataset_string, model_class_string, norm_type_string, approach_string,
            sample_count, gen_cf_for, out_dir):
    """Run genuine MACE for `sample_count` factual samples; return per-sample rows."""

    one_hot = model_class_string in {"lr", "mlp"}

    dataset_obj = loadData.loadDataset(
        dataset_string, return_one_hot=one_hot, load_from_cache=False, debug_flag=False
    )
    X_train, X_test, y_train, y_test = dataset_obj.getTrainTestSplit()
    standard_deviations = list(X_train.std())

    # MACE's own model (sklearn lr/mlp/tree/forest), trained by the library.
    model_trained = loadModel.loadModelForDataset(
        model_class_string, dataset_string, experiment_folder_name=None
    )

    # Predicted labels on the test set (MACE explains the model's own predictions).
    X_test_pred_labels = model_trained.predict(X_test)
    all_pred_data_df = X_test.copy()
    all_pred_data_df["y"] = X_test_pred_labels
    neg_pred_data_df = all_pred_data_df.where(all_pred_data_df["y"] == 0).dropna()
    pos_pred_data_df = all_pred_data_df.where(all_pred_data_df["y"] == 1).dropna()

    if gen_cf_for == "neg_only":
        iterate_over_data_df = neg_pred_data_df[:sample_count]
        observable_data_df = pos_pred_data_df
    elif gen_cf_for == "pos_only":
        iterate_over_data_df = pos_pred_data_df[:sample_count]
        observable_data_df = neg_pred_data_df
    else:  # neg_and_pos
        iterate_over_data_df = all_pred_data_df[:sample_count]
        observable_data_df = all_pred_data_df

    iterate_over_data_dict = iterate_over_data_df.T.to_dict()
    observable_data_dict = observable_data_df.T.to_dict()

    explanation_folder = os.path.join(
        out_dir, f"{dataset_string}__{model_class_string}__{norm_type_string}__{approach_string}"
    )
    os.makedirs(explanation_folder, exist_ok=True)

    rows = []
    for counter, (factual_sample_index, factual_sample) in enumerate(iterate_over_data_dict.items(), start=1):
        factual_sample["y"] = bool(factual_sample["y"])
        explanation_file_name = os.path.join(explanation_folder, f"sample_{factual_sample_index}.txt")

        print(f"\t[{dataset_string}/{model_class_string}/{norm_type_string}] "
              f"sample {counter}/{len(iterate_over_data_dict)} (idx {factual_sample_index})... ", end="", flush=True)

        explanation_object = generateExplanations(
            approach_string,
            explanation_file_name,
            model_trained,
            dataset_obj,
            factual_sample,
            norm_type_string,
            observable_data_dict,
            standard_deviations,
        )

        found = bool(explanation_object["cfe_found"])
        dist = float(explanation_object["cfe_distance"])
        cfe_time = float(explanation_object["cfe_time"])
        print(f"found={found} dist={dist:.4f} time={cfe_time:.2f}s")

        rows.append({
            "dataset": dataset_string,
            "model_class": model_class_string,
            "norm_type": norm_type_string,
            "approach": approach_string,
            "sample_index": factual_sample_index,
            "cfe_found": int(found),
            "cfe_plausible": int(bool(explanation_object["cfe_plausible"])),
            "cfe_distance": dist,
            "cfe_time": cfe_time,
        })

    return rows


def main():
    parser = argparse.ArgumentParser(description="Run genuine MACE on its native datasets/models and aggregate results.")
    parser.add_argument("-d", "--dataset", nargs="+", default=["adult", "credit", "compass"])
    parser.add_argument("-m", "--model_class", nargs="+", default=["tree", "forest"])
    parser.add_argument("-n", "--norm_type", nargs="+", default=["one_norm"])
    parser.add_argument("-a", "--approach", nargs="+", default=["MACE_eps_1e-3"])
    parser.add_argument("-s", "--sample_count", type=int, default=25)
    parser.add_argument("-g", "--gen_cf_for", type=str, default="neg_only")
    parser.add_argument("-o", "--out_dir", type=str, default="_results/mace_benchmark")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    all_rows = []
    for dataset_string in args.dataset:
        for model_class_string in args.model_class:
            for norm_type_string in args.norm_type:
                for approach_string in args.approach:
                    try:
                        rows = run_one(
                            dataset_string, model_class_string, norm_type_string,
                            approach_string, args.sample_count, args.gen_cf_for, args.out_dir,
                        )
                        all_rows.extend(rows)
                    except Exception as e:  # keep going across configs
                        print(f"\n[ERROR] {dataset_string}/{model_class_string}/{norm_type_string}/{approach_string}: {e}")

    if not all_rows:
        print("No results produced.")
        return

    per_sample = pd.DataFrame(all_rows)
    per_sample_path = os.path.join(args.out_dir, "mace_per_sample.csv")
    per_sample.to_csv(per_sample_path, index=False)

    # Aggregate per (dataset, model, norm, approach) using MACE's own metrics.
    summary = (
        per_sample.groupby(["dataset", "model_class", "norm_type", "approach"])
        .agg(
            n_samples=("cfe_found", "size"),
            coverage_pct=("cfe_found", lambda s: round(100.0 * s.mean(), 2)),
            mean_cfe_distance=("cfe_distance", lambda s: round(float(np.mean(s[s < np.inf])) if (s < np.inf).any() else float("nan"), 4)),
            mean_cfe_time_s=("cfe_time", lambda s: round(float(np.mean(s[s < np.inf])) if (s < np.inf).any() else float("nan"), 4)),
        )
        .reset_index()
    )
    summary_path = os.path.join(args.out_dir, "mace_results.csv")
    summary.to_csv(summary_path, index=False)

    print("\n" + summary.to_string(index=False))
    print(f"\nSaved per-sample  -> {per_sample_path}")
    print(f"Saved summary     -> {summary_path}")


if __name__ == "__main__":
    main()
