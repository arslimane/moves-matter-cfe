"""Counterfactual benchmark runner. All methods share the same factuals, model,
and normalized one-norm metric. See README for the method list."""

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
    if ds in REGISTRY:
        return GenericTask(ds, mc, n_factuals=n_factuals)
    return MaceTask(ds, mc, n_factuals=n_factuals)


def evaluate(task, name, generate_fn):
    """generate_fn(factual_values) -> (cf_values|None, found, seconds)."""
    rows = []
    cols = task.input_cols
    for sid in range(len(task.factuals)):
        factual = task.factuals.iloc[sid][cols].values.astype(float)
        task.black_box.reset()
        cf, found, secs = generate_fn(factual)
        rows.append(build_row(task, name, sid, factual, cf, found, secs))
    return rows


# --------------------------------------------------------------------------- #
# method drivers
# --------------------------------------------------------------------------- #
def run_our(task):
    rgcf = RGCF(task, n_grid=getattr(task, "n_grid", 9))
    return evaluate(task, "our", rgcf.generate)


def run_our_q(task):
    """RGCF-Search with its scan restricted to the 9-quantile pool the policies use (reviewer control)."""
    rgcf = RGCF(task, n_grid=getattr(task, "n_grid", 9), value_source="quantile")
    return evaluate(task, "our_q", rgcf.generate)


def run_exact_method(task, method):
    """Exact white-box solver (MACE / OCEAN) in a timed worker; queries are n/a."""
    cols = task.input_cols
    facts = [task.factuals.iloc[sid][cols].values.astype(float) for sid in range(len(task.factuals))]
    tree_model = task.model_class in {"tree", "forest", "rf100"} or task.model_class.startswith("rf:")
    if (method == "mace" and not getattr(task, "mace_ok", True)) or (method == "ocean" and not (tree_model or task.model_class == "xgb")):
        return [build_row(task, method, sid, f, None, False, 0.0, queries=np.nan, status="unsupported")
                for sid, f in enumerate(facts)]
    from exact_runner import run_exact
    spec = {"dataset": task.dataset_name, "model": task.model_class, "n_factuals": len(task.factuals)}
    res = run_exact(spec, method, list(range(len(facts))), getattr(task, "timeout", 200.0),
                    max_consecutive_timeouts=getattr(task, "skip_after", 0))
    return [build_row(task, method, sid, facts[sid], cf, found, secs, queries=np.nan, status=status)
            for sid, (cf, found, secs, status) in enumerate(res)]


def run_mace(task):
    return run_exact_method(task, "mace")


def run_certifai(task, seed=0):
    from methods_extra import run_certifai as _c
    return _c(task)


def run_dice(task, seed=0):
    from methods_extra import run_dice as _d
    return _d(task)


def _rl(algo, timesteps):
    def driver(task, seed=0):
        from methods_rl import run_rl
        return run_rl(task, algo=algo, total_timesteps=timesteps, seed=seed)
    return driver


def run_grpo(task, seed=0):
    from methods_rl import run_grpo as _g
    return _g(task, total_timesteps=RL_TIMESTEPS, seed=seed)


def _rgcfrl(algo, timesteps):
    """RGCF action space + reward, optimized by a learned policy (our RL method)."""
    def driver(task, seed=0):
        from methods_rl import run_rgcfrl
        return run_rgcfrl(task, algo=algo, total_timesteps=timesteps, seed=seed)
    return driver


def run_rgcfrl_grpo(task, seed=0):
    from methods_rl import run_rgcfrl_grpo as _g
    return _g(task, total_timesteps=RL_TIMESTEPS, seed=seed)


RL_TIMESTEPS = int(os.environ.get("RL_TIMESTEPS", "20000"))
DRIVERS = {"our": lambda task, seed=0: run_our(task),
           "mace": lambda task, seed=0: run_mace(task),
           "certifai": run_certifai, "dice": run_dice,
           "dice_genetic": lambda task, seed=0: __import__("methods_extra").run_dice(task, method="genetic"),
           "nice": lambda task, seed=0: __import__("methods_extra").run_nice(task),
           "nice_prox": lambda task, seed=0: __import__("methods_extra").run_nice(task, "proximity"),
           "our_q": lambda task, seed=0: run_our_q(task),
    "our_both": lambda task, seed=0: evaluate(task, "our_both", RGCF(task, n_grid=getattr(task, "n_grid", 9), both_stages=True).generate),
    "nice_r": lambda task, seed=0: __import__("methods_extra").run_nice(task, "sparsity", refine=True),
    "nice_prox_r": lambda task, seed=0: __import__("methods_extra").run_nice(task, "proximity", refine=True),
           "ocean": lambda task, seed=0: run_exact_method(task, "ocean"),
           "cfrl": lambda task, seed=0: __import__("methods_extra").run_cfrl(task, seed=seed),
           "ppo": _rl("ppo", RL_TIMESTEPS), "a2c": _rl("a2c", RL_TIMESTEPS),
           "dqn": _rl("dqn", RL_TIMESTEPS), "ddqn": _rl("ddqn", RL_TIMESTEPS),
           "grpo": run_grpo,
           # RGCF-RL: our method's action space + reward, learned policies
           "rgcfrl_ppo": _rgcfrl("ppo", RL_TIMESTEPS), "rgcfrl_a2c": _rgcfrl("a2c", RL_TIMESTEPS),
           "rgcfrl_dqn": _rgcfrl("dqn", RL_TIMESTEPS), "rgcfrl_ddqn": _rgcfrl("ddqn", RL_TIMESTEPS),
           "rgcfrl_grpo": run_rgcfrl_grpo}


def _grid(source, opt):
    """Ablation-grid driver: training-free optimizer `opt` over value source `source`."""
    def driver(task, seed=0):
        import search_grid as sg
        ng = getattr(task, "n_grid", 9)
        if opt == "exh":
            fn = lambda f: sg.exhaustive_single_edit(task, f, source, ng)
        elif opt == "greedy":
            fn = lambda f: sg.greedy(task, f, source, ng)
        else:  # random search with the same candidate budget as exhaustive
            fn = lambda f: sg.random_search(task, f, source, sg.exhaustive_budget(task, f, source, ng),
                                            seed=seed, n_grid=ng)
        return evaluate(task, f"grid_{source}_{opt}", lambda f: fn(task.round_ints(f)))
    return driver


for _src in ("uniform", "quantile", "all", "increment", "hybrid", "uniform_full", "increment_reach"):
    for _opt in ("exh", "greedy", "rand"):
        DRIVERS[f"grid_{_src}_{_opt}"] = _grid(_src, _opt)

# methods with a training seed; every other method runs once with seed 0
SEEDED = {"ppo", "a2c", "dqn", "ddqn", "grpo",
          "rgcfrl_ppo", "rgcfrl_a2c", "rgcfrl_dqn", "rgcfrl_ddqn", "rgcfrl_grpo"}
SEEDED |= {"cfrl"}
SEEDED |= {f"grid_{s}_rand" for s in ("uniform", "quantile", "all", "increment", "hybrid", "uniform_full", "increment_reach")}
KEY = ["dataset", "model", "method", "seed", "sample"]


def merge_rows(path, rows):
    """Merge new per-sample rows into the CSV at `path`; same key -> newest wins."""
    new = pd.DataFrame(rows)
    if os.path.exists(path):
        old = pd.read_csv(path, keep_default_na=False, na_values=[""])
        if "seed" not in old.columns:
            old["seed"] = 0
        new = pd.concat([old, new], ignore_index=True).drop_duplicates(subset=KEY, keep="last")
    new.to_csv(path, index=False)
    return new


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("-d", "--datasets", nargs="+", default=["adult", "credit", "compass"])
    ap.add_argument("-m", "--models", nargs="+", default=["tree", "forest"])
    ap.add_argument("--methods", nargs="+", default=["our", "mace"])
    ap.add_argument("-n", "--n_factuals", type=int, default=25)
    ap.add_argument("-o", "--out", default="_results_ijcai")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0], help="training seeds (RL methods only)")
    ap.add_argument("--tag", default="", help="appended to method names as name@tag")
    ap.add_argument("--timeout", type=float, default=200.0, help="per-instance timeout for exact methods (s)")
    ap.add_argument("--skip-after", type=int, default=0,
                    help="exact methods: after this many timeouts in a row, record the rest as timeouts (0 = off)")
    ap.add_argument("--source", default="quantile", help="RGCF-RL value source (ablation grid)")
    ap.add_argument("--ngrid", type=int, default=9, help="quantile grid size for RGCF / grid methods")
    return ap


def summarize(per_sample):
    nanmean = lambda s, nd: round(float(np.nanmean(s)), nd) if s.notna().any() else np.nan
    agg = dict(n=("found", "size"),
               coverage_pct=("found", lambda s: round(100 * s.mean(), 2)),
               mean_distance=("distance", lambda s: nanmean(s, 4)),
               mean_sparsity=("sparsity", lambda s: nanmean(s, 2)),
               mean_time_s=("time", lambda s: round(float(np.mean(s)), 3)))
    for col, name, nd in [("plausibility", "mean_plausibility", 4), ("queries", "mean_queries", 1)]:
        if col in per_sample.columns:
            agg[name] = (col, lambda s, nd=nd: nanmean(s, nd))
    if "train_time" in per_sample.columns:
        agg["train_time_s"] = ("train_time", lambda s: round(float(np.nanmean(s)), 3) if s.notna().any() else 0.0)
    return per_sample.groupby(["dataset", "model", "method", "seed"]).agg(**agg).reset_index()


# --------------------------------------------------------------------------- #
def main():
    from full_speed import full_speed
    full_speed()
    args = build_parser().parse_args()
    os.makedirs(args.out, exist_ok=True)
    per_sample_path = os.path.join(args.out, "compare_per_sample.csv")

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
            task.timeout, task.skip_after = args.timeout, args.skip_after
            task.value_source, task.n_grid = args.source, args.ngrid
            for method in args.methods:
                if method not in DRIVERS:
                    print(f"  [skip] unknown method {method}")
                    continue
                for seed in (args.seeds if method in SEEDED else [0]):
                    t0 = time.perf_counter()
                    task.black_box.reset()  # RL drivers read training queries from here
                    try:
                        rows = DRIVERS[method](task, seed=seed)
                    except Exception as e:
                        print(f"  [skip] {method} seed={seed} on {ds}/{mc}: {repr(e)[:80]}")
                        continue
                    for r in rows:
                        r["seed"] = seed
                        if args.tag:
                            r["method"] = f"{r['method']}@{args.tag}"
                    merge_rows(per_sample_path, rows)  # checkpoint after every method/seed
                    cov = np.mean([r["found"] for r in rows])
                    found_any = any(r["found"] for r in rows)
                    dist = np.nanmean([r["distance"] for r in rows]) if found_any else float("nan")
                    q = np.mean([r.get("queries", np.nan) for r in rows])
                    train = max((r.get("train_time", 0.0) for r in rows), default=0.0)
                    print(f"  {method:12s} seed={seed} coverage={cov*100:5.1f}%  mean_dist={dist:.4f}  "
                          f"queries={q:.0f}  train={train:.1f}s  total={time.perf_counter()-t0:.1f}s",
                          flush=True)

    per_sample = pd.read_csv(per_sample_path, keep_default_na=False, na_values=[""])
    summary = summarize(per_sample)
    summary.to_csv(os.path.join(args.out, "compare_summary.csv"), index=False)
    print(f"\nSaved -> {os.path.join(args.out, 'compare_summary.csv')}")


if __name__ == "__main__":
    main()
