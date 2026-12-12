"""Test-only solvers for exact_runner (imported by name inside the worker)."""
import time


def sleep_solver(task, sid):
    time.sleep(sid)
    return [float(sid)], True


_PREPARED = []


def slow_prepare_solver(task, sid):
    return [float(sid)], bool(_PREPARED)  # only valid once prepare() has run in this worker


def _slow_prepare(task):
    time.sleep(3)  # e.g. starting a solver server / building its model
    _PREPARED.append(True)


slow_prepare_solver.prepare = _slow_prepare


def timeout_echo_solver(task, sid):
    return [float(task.timeout)], True
