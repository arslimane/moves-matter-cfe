# Train FastKAN black-box classifiers for each dataset.
import argparse
import os

from Classifier_model import train_model, load_classifier_with_preprocessing, test_model_accuracy

DATASETS = [
    ("breast_cancer", "data/breast_cancer.csv"),
    ("diabetes",      "data/diabetes.csv"),
    ("adult",         "data/adult.csv"),
    ("bank",          "data/bank.csv"),
]


def train_one(name, dataset_path):
    # train a FastKAN classifier for `name`, save artifacts, and report test accuracy
    model_path = os.path.join("classification_models", f"{name}_model.pt")
    # remove any old MLP-era checkpoint so the FastKAN one is fresh
    for p in (model_path,
              model_path.replace(".pt", "_encoders.pkl"),
              model_path.replace(".pt", "_scaler.pkl")):
        if os.path.exists(p):
            os.remove(p)
    print(f"\n=== Training FastKAN classifier on {name} ===")
    train_model(dataset_path, model_path)
    # post-train accuracy
    model, le, sc = load_classifier_with_preprocessing(dataset_path, model_path)
    acc, _, _ = test_model_accuracy(model, dataset_path, le, sc, test_split=0.2)
    return acc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="*", default=None)
    args = parser.parse_args()

    selected = [d for d in DATASETS if (not args.datasets or d[0] in args.datasets)]
    os.makedirs("classification_models", exist_ok=True)
    results = {name: train_one(name, path) for name, path in selected}
    print("\n=== summary (test accuracy) ===")
    for k, v in results.items():
        print(f"  {k}: {v*100:.2f}%")


if __name__ == "__main__":
    main()
