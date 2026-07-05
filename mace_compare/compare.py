"""
Unified counterfactual comparison on MACE's own datasets + sklearn models.

Every method is evaluated on the SAME factual samples and scored with the SAME
metric (MACE's normalized one-norm distance), so numbers are directly comparable.

Methods: our (RGCF), mace, certifai, dice, grpo, ppo, a2c, dqn, ddqn.
"""

import os
import sys
import time
import argparse
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "CounterFactualExplanations_clean"))

from bridge import MaceTask          # noqa: E402
from generic_task import GenericTask, REGISTRY  # noqa: E402
from our_method import RGCF          # noqa: E402
from metrics import build_row        # noqa: E402


def make_task(ds, mc, n_factuals):
    """MACE bridge for built-in datasets; CSV-backed GenericTask otherwise."""
    if ds in REGISTRY:
        return GenericTask(ds, mc, n_factuals=n_factuals)
    return MaceTask(ds, mc, n_factuals=n_factuals)


# --------------------------------------------------------------------------- #
# evaluation helper: turn a per-factual generator into metric rows
# --------------------------------------------------------------------------- #
def evaluate(task, name, generate_fn):
    """generate_fn(factual_values) -> (cf_values|None, found, seconds)."""
    rows = []
    cols = task.input_cols
    for sid in range(len(task.factuals)):
        factual = task.factuals.iloc[sid][cols].values.astype(float)
        cf, found, secs = generate_fn(factual)
        rows.append(build_row(task, name, sid, factual, cf, found, secs))
    return rows


# --------------------------------------------------------------------------- #
# method drivers
# --------------------------------------------------------------------------- #
def run_our(task):
    rgcf = RGCF(task)
    return evaluate(task, "our", rgcf.generate)


def run_mace(task, epsilon=1e-3):
    import generateSATExplanations
    from pysmt.environment import reset_env, get_env
    reset_env()  # avoid pysmt global symbol-cache collisions across tasks
    get_env().enable_infix_notation = True  # MACE's formulas use infix operators
    # Built-in MaceTask exposes its dataset as dataset_obj (kurz == input_cols);
    # GenericTask provides a separately-built genuine MACE dataset as mace_dataset.
    mace_ds = getattr(task, "mace_dataset", task.dataset_obj)
    kcols = list(mace_ds.getInputAttributeNames("kurz"))   # x0..xn, aligned to input_cols
    ocol = mace_ds.getOutputAttributeNames("kurz")[0]
    is_int = [task.input_cols[i] in task.int_cols for i in range(len(kcols))]

    def gen(factual):
        fsample = {kcols[i]: (int(factual[i]) if is_int[i] else float(factual[i]))
                   for i in range(len(kcols))}
        fsample[ocol] = bool(task.predict_row(factual))  # predicted class
        t0 = time.perf_counter()
        try:
            obj = generateSATExplanations.genExp(
                os.devnull, task.sklearn_model, mace_ds, fsample,
                task.norm_type, "mace", epsilon)
            secs = time.perf_counter() - t0
            cfe = obj["cfe_sample"]
            cf = np.array([float(cfe[kcols[i]]) for i in range(len(kcols))])
            return cf, bool(obj["cfe_found"]), secs
        except Exception:
            return None, False, time.perf_counter() - t0

    return evaluate(task, "mace", gen)


def run_certifai(task):
    from methods_extra import run_certifai as _c
    return _c(task)


def run_dice(task):
    from methods_extra import run_dice as _d
    return _d(task)


def _rl(algo, timesteps):
    def driver(task):
        from methods_rl import run_rl
        return run_rl(task, algo=algo, total_timesteps=timesteps)
    return driver


def run_grpo(task):
    from methods_rl import run_grpo as _g
    return _g(task)


def _rgcfrl(algo, timesteps):
    """RGCF action space + reward, optimized by a learned policy (our RL method)."""
    def driver(task):
        from methods_rl import run_rgcfrl
        return run_rgcfrl(task, algo=algo, total_timesteps=timesteps)
    return driver


def run_rgcfrl_grpo(task):
    from methods_rl import run_rgcfrl_grpo as _g
    return _g(task)


RL_TIMESTEPS = int(os.environ.get("RL_TIMESTEPS", "20000"))
DRIVERS = {"our": run_our, "mace": run_mace, "certifai": run_certifai, "dice": run_dice,
           "ppo": _rl("ppo", RL_TIMESTEPS), "a2c": _rl("a2c", RL_TIMESTEPS),
           "dqn": _rl("dqn", RL_TIMESTEPS), "ddqn": _rl("ddqn", RL_TIMESTEPS),
           "grpo": run_grpo,
           # RGCF-RL: our method's action space + reward, learned policies
           "rgcfrl_ppo": _rgcfrl("ppo", RL_TIMESTEPS), "rgcfrl_a2c": _rgcfrl("a2c", RL_TIMESTEPS),
           "rgcfrl_dqn": _rgcfrl("dqn", RL_TIMESTEPS), "rgcfrl_ddqn": _rgcfrl("ddqn", RL_TIMESTEPS),
           "rgcfrl_grpo": run_rgcfrl_grpo}


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-d", "--datasets", nargs="+", default=["adult", "credit", "compass"])
    ap.add_argument("-m", "--models", nargs="+", default=["tree", "forest"])
    ap.add_argument("--methods", nargs="+", default=["our", "mace"])
    ap.add_argument("-n", "--n_factuals", type=int, default=25)
    ap.add_argument("-o", "--out", default="_results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    all_rows = []
    for ds in args.datasets:
        for mc in args.models:
            print(f"\n=== {ds} / {mc} ===", flush=True)
            try:
                task = make_task(ds, mc, args.n_factuals)
            except Exception as e:
                print(f"  [skip task] {ds}/{mc}: {e}")
                continue
            if len(task.factuals) == 0:
                print(f"  [skip task] {ds}/{mc}: no negative-class instances under this model")
                continue
            for method in args.methods:
                if method not in DRIVERS:
                    print(f"  [skip] unknown method {method}")
                    continue
                t0 = time.perf_counter()
                try:
                    rows = DRIVERS[method](task)
                except Exception as e:
                    print(f"  [skip] {method} on {ds}/{mc}: {repr(e)[:80]}")
                    continue
                all_rows.extend(rows)
                cov = np.mean([r["found"] for r in rows])
                found_any = any(r["found"] for r in rows)
                dist = np.nanmean([r["distance"] for r in rows]) if found_any else float("nan")
                plaus = np.nanmean([r.get("plausibility", np.nan) for r in rows]) if found_any else float("nan")
                train = max((r.get("train_time", 0.0) for r in rows), default=0.0)
                print(f"  {method:8s} coverage={cov*100:5.1f}%  mean_dist={dist:.4f}  "
                      f"plausibility={plaus:.4f}  train={train:.1f}s  "
                      f"total={time.perf_counter()-t0:.1f}s", flush=True)

    per_sample_path = os.path.join(args.out, "compare_per_sample.csv")
    new = pd.DataFrame(all_rows)
    if os.path.exists(per_sample_path):
        old = pd.read_csv(per_sample_path)
        per_sample = (pd.concat([old, new], ignore_index=True)
                      .drop_duplicates(subset=["dataset", "model", "method", "sample"], keep="last"))
    else:
        per_sample = new
    per_sample.to_csv(per_sample_path, index=False)

    nanmean = lambda s, nd: round(float(np.nanmean(s)), nd) if s.notna().any() else np.nan
    agg = dict(n=("found", "size"),
               coverage_pct=("found", lambda s: round(100 * s.mean(), 2)),
               mean_distance=("distance", lambda s: nanmean(s, 4)),
               mean_sparsity=("sparsity", lambda s: nanmean(s, 2)),
               mean_time_s=("time", lambda s: round(float(np.mean(s)), 3)))
    if "plausibility" in per_sample.columns:
        agg["mean_plausibility"] = ("plausibility", lambda s: nanmean(s, 4))
    if "train_time" in per_sample.columns:
        # one-time policy-training cost (constant per task; 0 for search methods)
        agg["train_time_s"] = ("train_time", lambda s: round(float(np.nanmean(s)), 3) if s.notna().any() else 0.0)
    summary = (per_sample.groupby(["dataset", "model", "method"]).agg(**agg).reset_index())
    summary.to_csv(os.path.join(args.out, "compare_summary.csv"), index=False)
    print("\n" + summary.to_string(index=False))
    print(f"\nSaved -> {os.path.join(args.out, 'compare_summary.csv')}")


if __name__ == "__main__":
    main()
