"""OCEAN (exact CP counterfactuals for tree ensembles) behind a JSON-lines pipe.

Runs under the Python 3.12 env (.venv-ocean) because oceanpy needs it. Protocol:
  {"init": {"model": <joblib path>, "train_csv": <path>, "parent_pid": int}} -> "ready"
  {"x": [...], "y": int, "max_time": int} -> {"cf": [...] | null, "status": CP-SAT status name}
Every feature is declared continuous, so OCEAN scales each by its range and its L1
objective is (m x) MACE's normalized one-norm. The model's split thresholds are mapped
into that scaled space exactly; counterfactuals are mapped back to raw units."""

import copy
import ctypes
import json
import os
import sys
import threading

import joblib
import numpy as np
import pandas as pd


def _die_with_parent(pid):
    """Exit when the parent process ends (a killed worker must not leave us running)."""
    k32 = ctypes.windll.kernel32
    h = k32.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
    if h:
        k32.WaitForSingleObject(h, 0xFFFFFFFF)
    os._exit(1)


def _as_forest(model):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.tree import DecisionTreeClassifier
    if isinstance(model, DecisionTreeClassifier):  # OCEAN explains ensembles: wrap one tree
        rf = RandomForestClassifier(n_estimators=1)
        rf.estimators_ = [model]
        for a in ("classes_", "n_classes_", "n_outputs_", "n_features_in_"):
            setattr(rf, a, getattr(model, a))
        return rf
    return model


def _init(cfg):
    from ocean import ConstraintProgrammingExplainer
    from ocean.feature import parse_features
    raw = pd.read_csv(cfg["train_csv"]).astype(float)
    data, mapper = parse_features(raw, drop_constant=False, scale=True)
    assert list(data.columns) == list(raw.columns), "OCEAN changed the feature layout"
    lo, hi = raw.min().values, raw.max().values
    plo, phi = data.astype(float).min().values, data.astype(float).max().values
    span = np.where(hi > lo, hi - lo, 1.0)
    slope = np.where(hi > lo, (phi - plo) / span, 1.0)
    icpt = np.where(hi > lo, plo - slope * lo, 0.0)  # constant column: OCEAN scales it to NaN; keep raw
    ints = np.isin(raw.columns, cfg.get("ints", []))
    # Integer features: move each threshold to the half-integer that splits the integers the same way
    # (sklearn: v <= t iff v <= floor(t) + .5; XGBoost: v < t iff v < ceil(t) - .5). Exact on integers, and
    # no region of the continuous relaxation is left without an integer, so rounding cannot fail.
    if cfg.get("xgb"):  # XGBoost: rescale the split thresholds of internal nodes in the JSON dump
        import xgboost as xgb
        js = json.load(open(cfg["model"]))
        js["learner"]["feature_names"] = list(raw.columns)  # trained on arrays: OCEAN maps splits by name
        js["learner"]["feature_types"] = ["float"] * len(raw.columns)
        for t in js["learner"]["gradient_booster"]["model"]["trees"]:
            for n, (f, left) in enumerate(zip(t["split_indices"], t["left_children"])):
                if left != -1:
                    v = t["split_conditions"][n]
                    t["split_conditions"][n] = float(slope[f] * (np.ceil(v) - 0.5 if ints[f] else v) + icpt[f])
        model = xgb.Booster()
        model.load_model(bytearray(json.dumps(js), "utf-8"))
        return ConstraintProgrammingExplainer(model, mapper=mapper), slope, icpt, hi <= lo
    model = copy.deepcopy(_as_forest(joblib.load(cfg["model"])))
    for est in model.estimators_:
        t = est.tree_
        for node in range(t.node_count):
            f = t.feature[node]
            if f >= 0:
                v = t.threshold[node]
                t.threshold[node] = slope[f] * (np.floor(v) + 0.5 if ints[f] else v) + icpt[f]
    return ConstraintProgrammingExplainer(model, mapper=mapper), slope, icpt, hi <= lo


def main():
    explainer = slope = icpt = const = None
    for line in sys.stdin:
        msg = json.loads(line)
        if "init" in msg:
            threading.Thread(target=_die_with_parent, args=(msg["init"]["parent_pid"],), daemon=True).start()
            explainer, slope, icpt, const = _init(msg["init"])
            print("ready", flush=True)
            continue
        x = slope * np.asarray(msg["x"], float) + icpt
        w = os.environ.get("OCEAN_WORKERS")  # CP-SAT threads; unset = all cores
        e = explainer.explain(x, y=int(msg["y"]), norm=1, max_time=int(msg["max_time"]), num_workers=int(w) if w else None)
        cf = None
        if e is not None:  # a constant column can't be split on: the factual's value is the answer
            cf = np.where(const, msg["x"], (np.asarray(e.to_numpy(), float).reshape(-1) - icpt) / slope).tolist()
        print(json.dumps({"cf": cf, "status": explainer.get_solving_status()}), flush=True)


if __name__ == "__main__":
    from full_speed import full_speed  # sibling module, stdlib only
    full_speed()
    main()
