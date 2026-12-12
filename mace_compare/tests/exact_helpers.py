"""Test-only solvers for exact_runner (imported by name inside the worker)."""
import time


def sleep_solver(task, sid):
    time.sleep(sid)
    return [float(sid)], True
