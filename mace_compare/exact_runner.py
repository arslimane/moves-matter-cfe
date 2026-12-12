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
    task = None
    if task_spec is not None:
        from compare import make_task
        task = make_task(task_spec["dataset"], task_spec["model"], task_spec["n_factuals"])
    solver = _resolve(method)
    out_q.put("ready")
    while True:
        sid = in_q.get()
        if sid is None:
            return
        t0 = time.perf_counter()
        try:
            cf, found = solver(task, sid)
            out_q.put((sid, cf, bool(found), time.perf_counter() - t0, "ok" if found else "fail"))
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


def run_exact(task_spec, method, factual_ids, timeout_s, max_consecutive_timeouts=3):
    """-> list of (cf | None, found, secs, status) in factual_ids order;
    status in {"ok", "fail", "timeout", "skipped"}."""
    results, worker, streak = [], None, 0
    try:
        for sid in factual_ids:
            if streak >= max_consecutive_timeouts:
                results.append((None, False, 0.0, "skipped"))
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
    joblib.dump(task.sklearn_model, model_path)
    task.train_frame[task.input_cols].to_csv(csv_path, index=False)
    server = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ocean_server.py")
    proc = subprocess.Popen([OCEAN_PY, server], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, text=True)
    proc.stdin.write(json.dumps({"init": {"model": model_path, "train_csv": csv_path,
                                          "parent_pid": os.getpid()}}) + "\n")
    proc.stdin.flush()
    if proc.stdout.readline().strip() != "ready":
        raise RuntimeError("OCEAN server failed to start")
    _OCEAN["proc"] = proc
    return proc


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
    cf = json.loads(proc.stdout.readline())["cf"]
    if cf is None:
        return None, False
    cf = task.round_ints(np.asarray(cf, float))
    return cf, task.predict_row(cf) == target
