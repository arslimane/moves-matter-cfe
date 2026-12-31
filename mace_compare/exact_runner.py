"""Run an exact (white-box) counterfactual solver in a worker process with a
per-instance timeout. A hung solver is killed and the worker restarted; after
`max_consecutive_timeouts` timeouts in a row the remaining ids are skipped."""

import importlib
import os
import multiprocessing as mp
import queue
import time

READY_TIMEOUT_S = 900  # building a task (data + model) inside the worker

# name -> "module:function"; a solver is solver(task, sid) -> (cf_values | None, found)
SOLVERS = {"mace": "exact_runner:mace_solver", "ocean": "exact_runner:ocean_solver"}


def _resolve(method):
    ref = SOLVERS.get(method, method)
    mod, fn = ref.split(":")
    return getattr(importlib.import_module(mod), fn)


def _worker(task_spec, method, in_q, out_q):
    from full_speed import full_speed
    full_speed()  # spawned workers do not inherit the parent's opt-out
    task = None
    if task_spec is not None:
        from compare import make_task
        task = make_task(task_spec["dataset"], task_spec["model"], task_spec["n_factuals"])
        task.timeout = task_spec.get("timeout", 200.0)
    solver = _resolve(method)
    if getattr(solver, "prepare", None):  # one-time setup (e.g. a solver server) before any clock runs
        solver.prepare(task)
    out_q.put("ready")
    while True:
        sid = in_q.get()
        if sid is None:
            return
        t0 = time.perf_counter()
        try:
            res = solver(task, sid)  # (cf, found) or (cf, found, status)
            cf, found = res[0], bool(res[1])
            status = res[2] if len(res) > 2 else ("ok" if found else "fail")
            out_q.put((sid, cf, found, time.perf_counter() - t0, status))
        except Exception:
            out_q.put((sid, None, False, time.perf_counter() - t0, "fail"))


class _Worker:
    def __init__(self, task_spec, method):
        ctx = mp.get_context("spawn")
        self.in_q, self.out_q = ctx.Queue(), ctx.Queue()
        self.proc = ctx.Process(target=_worker, args=(task_spec, method, self.in_q, self.out_q),
                                daemon=True)
        self.proc.start()
        deadline = time.perf_counter() + READY_TIMEOUT_S
        while True:  # poll so a worker that dies while importing fails fast
            try:
                if self.out_q.get(timeout=1) == "ready":
                    return
            except queue.Empty:
                pass
            if not self.proc.is_alive() or time.perf_counter() > deadline:
                self.kill()
                raise RuntimeError(f"exact worker failed to start (exitcode {self.proc.exitcode})")

    def kill(self):
        self.proc.terminate()
        self.proc.join(5)

    def close(self):
        self.in_q.put(None)
        self.proc.join(10)
        if self.proc.is_alive():
            self.kill()


def run_exact(task_spec, method, factual_ids, timeout_s, max_consecutive_timeouts=0):
    """-> list of (cf | None, found, secs, status) in factual_ids order;
    status in {"ok", "fail", "timeout", "skipped"}. With max_consecutive_timeouts > 0, ids after that
    many timeouts in a row are skipped and recorded as timeouts (time = timeout_s); 0 = never skip."""
    results, worker, streak = [], None, 0
    if task_spec is not None:
        task_spec = dict(task_spec, timeout=timeout_s)
    try:
        for sid in factual_ids:
            if max_consecutive_timeouts and streak >= max_consecutive_timeouts:
                results.append((None, False, float(timeout_s), "skipped"))
                continue
            if worker is None:
                worker = _Worker(task_spec, method)
            worker.in_q.put(sid)
            try:
                _, cf, found, secs, status = worker.out_q.get(timeout=timeout_s)
                results.append((cf, found, secs, status))
                streak = 0
            except queue.Empty:
                worker.kill()
                worker = None
                results.append((None, False, float(timeout_s), "timeout"))
                streak += 1
    finally:
        if worker is not None:
            worker.close()
    return results


def mace_solver(task, sid, epsilon=1e-3):
    """Reference MACE (SMT) counterfactual for factual `sid` of `task`."""
    import os
    import numpy as np
    import generateSATExplanations
    from pysmt.environment import get_env, reset_env
    reset_env()  # avoid pysmt global symbol-cache collisions across factuals
    get_env().enable_infix_notation = True  # MACE's formulas use infix operators
    mace_ds = getattr(task, "mace_dataset", task.dataset_obj)
    kcols = list(mace_ds.getInputAttributeNames("kurz"))  # x0..xn, aligned to input_cols
    ocol = mace_ds.getOutputAttributeNames("kurz")[0]
    factual = task.factuals.iloc[sid][task.input_cols].values.astype(float)
    fsample = {k: (int(factual[i]) if task.input_cols[i] in task.int_cols else float(factual[i]))
               for i, k in enumerate(kcols)}
    fsample[ocol] = bool(task.predict_row(factual))  # predicted class
    obj = generateSATExplanations.genExp(os.devnull, task.sklearn_model, mace_ds, fsample,
                                         task.norm_type, "mace", epsilon)
    cfe = obj["cfe_sample"]
    cf = np.array([float(cfe[k]) for k in kcols])
    return cf, bool(obj["cfe_found"])


_OCEAN = {}  # one OCEAN server per worker process
OCEAN_PY = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        ".venv-ocean", "Scripts", "python.exe")


def _ocean_train_csv(task, path):
    """Training rows plus the task's lower/upper bounds: OCEAN scales each feature by the min/max of
    this CSV, so its L1 equals MACE's normalized distance (task._range) and factuals stay in range."""
    import pandas as pd
    cols = task.input_cols
    bounds = pd.DataFrame([[task.lower[c] for c in cols], [task.upper[c] for c in cols]], columns=cols)
    pd.concat([task.train_frame[cols], bounds], ignore_index=True).to_csv(path, index=False)
    return path


def _ocean_server(task):
    import json
    import subprocess
    import tempfile
    import joblib
    if "proc" in _OCEAN:
        return _OCEAN["proc"]
    if not os.path.exists(OCEAN_PY):
        raise RuntimeError(f"OCEAN env missing: {OCEAN_PY} (uv venv .venv-ocean --python 3.12)")
    tmp = tempfile.mkdtemp(prefix="ocean_")
    model_path, csv_path = os.path.join(tmp, "model.joblib"), os.path.join(tmp, "train.csv")
    is_xgb = task.model_class == "xgb"
    if is_xgb:  # the OCEAN venv has another xgboost: hand over the portable JSON dump
        model_path = os.path.join(tmp, "model.json")
        task.sklearn_model.get_booster().save_model(model_path)
    else:
        joblib.dump(task.sklearn_model, model_path)
    _ocean_train_csv(task, csv_path)
    server = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ocean_server.py")
    proc = subprocess.Popen([OCEAN_PY, server], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, text=True)
    proc.stdin.write(json.dumps({"init": {"model": model_path, "train_csv": csv_path, "xgb": is_xgb, "ints": [c for c in task.input_cols if c in task.int_cols],
                                          "parent_pid": os.getpid()}}) + "\n")
    proc.stdin.flush()
    if proc.stdout.readline().strip() != "ready":
        raise RuntimeError("OCEAN server failed to start")
    _OCEAN["proc"] = proc
    return proc


def _snap_to_splits(model, x, cf, ints, keep, tol):
    """Per feature, the point nearest x past the splits OCEAN's cf crossed, as sklearn sees it
    (it tests float32(v) <= t; OCEAN returns t plus float noise). Features with keep=False stay at x.
    tol[j]: OCEAN solves in [-.5, .5]-scaled space, so after unscaling its cf can land up to ~tol short of the
    split it meant to cross; a split within tol of cf counts as crossed."""
    import numpy as np
    trees = getattr(model, "estimators_", [model])
    out = np.array(x, float)
    x32 = x.astype(np.float32)
    for j in np.where(keep)[0]:
        th = np.unique(np.concatenate([e.tree_.threshold[e.tree_.feature == j] for e in trees]))
        seen = np.floor(th) + 0.5 if ints[j] else th  # thresholds as OCEAN saw them (ocean_server)
        if cf[j] > x[j]:
            t = th[(x32[j] <= th) & (seen < cf[j] + tol[j])]
            if len(t):
                out[j] = np.floor(t.max()) + 1 if ints[j] else float(np.nextafter(np.float32(t.max()), np.float32(np.inf)))
        else:
            t = th[(cf[j] - tol[j] <= seen) & (th < x32[j])]
            if len(t):
                t32 = np.float32(t.min())
                out[j] = np.floor(t.min()) if ints[j] else float(t32 if t32 <= t.min() else np.nextafter(t32, np.float32(-np.inf)))
    return out


def _snap_xgb(model, x, cf, ints, keep, tol):
    """XGBoost goes left iff float32(v) < t: per moved feature, the point nearest x past the splits cf crossed."""
    import numpy as np
    booster = model.get_booster()
    names = booster.feature_names or [f"f{j}" for j in range(len(x))]  # trees name features as trained
    df = booster.trees_to_dataframe()
    df = df[df["Feature"] != "Leaf"]
    out = np.array(x, float)
    for j in np.where(keep)[0]:
        th = np.unique(df.loc[df["Feature"] == names[j], "Split"].astype(np.float32).values)
        seen = np.ceil(th) - 0.5 if ints[j] else th  # thresholds as OCEAN saw them (ocean_server)
        c = cf[j]
        if cf[j] > x[j]:  # cross upward: need v >= t
            t = th[(th > np.float32(x[j])) & (seen <= c + tol[j])]
            if len(t):
                out[j] = np.ceil(t.max()) if ints[j] else float(t.max())
        else:  # cross downward: need v < t
            t = th[(th <= np.float32(x[j])) & (seen > c - tol[j])]
            if len(t):
                out[j] = np.ceil(t.min()) - 1 if ints[j] else float(np.nextafter(np.float32(t.min()), np.float32(-np.inf)))
    return out


def ocean_solver(task, sid):
    """Exact OCEAN (CP-SAT backend, free) counterfactual for factual `sid` of `task`."""
    import json
    import numpy as np
    proc = _ocean_server(task)
    factual = task.factuals.iloc[sid][task.input_cols].values.astype(float)
    target = 1 - task.predict_row(factual)
    max_time = max(int(getattr(task, "timeout", 200.0)) - 10, 5)
    proc.stdin.write(json.dumps({"x": factual.tolist(), "y": target, "max_time": max_time}) + "\n")
    proc.stdin.flush()
    out = json.loads(proc.stdout.readline())
    if out["cf"] is None and out.get("status") in ("FEASIBLE", "UNKNOWN"):  # limit hit before any solution
        return None, False, "timeout"
    if out["cf"] is None:
        return None, False, "infeasible"
    raw = np.asarray(out["cf"], float)
    ints = np.array([c in task.int_cols for c in task.input_cols])
    rng = np.array([task.upper[c] - task.lower[c] for c in task.input_cols], float)
    moved = raw != factual
    tol = 1e-5 * np.maximum(rng, 1e-12)  # unscaling noise of OCEAN's answer (see _snap_to_splits)
    # tiny moves are float noise unless the CF needs them (a near-zero-cost crossing of a split at x)
    snap = _snap_xgb if task.model_class == "xgb" else _snap_to_splits
    for keep in (moved & (np.abs(raw - factual) > 1e-6 * np.maximum(rng, 1e-12)), moved):
        cf = task.round_ints(snap(task.sklearn_model, factual, raw, ints, keep, tol))
        if task.predict_row(cf) == target:
            # limit hit with a valid but unproven answer: counts as solved, kept out of the exact reference
            return (cf, True, "incumbent") if out.get("status") == "FEASIBLE" else (cf, True)
    return cf, False, "rounding"


ocean_solver.prepare = _ocean_server  # server start + CP model build happen before the first clock
