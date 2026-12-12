import multiprocessing

from exact_runner import run_exact

SLEEP = "exact_helpers:sleep_solver"


def test_timeout_marks_and_continues():
    res = run_exact(None, SLEEP, [0, 5, 0], timeout_s=2)
    assert [r[3] for r in res] == ["ok", "timeout", "ok"]
    assert res[0][1] is True and res[1][1] is False and res[1][0] is None


def test_consecutive_timeouts_skip_rest():
    res = run_exact(None, SLEEP, [5, 5, 5, 0], timeout_s=1, max_consecutive_timeouts=3)
    assert [r[3] for r in res] == ["timeout", "timeout", "timeout", "skipped"]


def test_no_zombie():
    run_exact(None, SLEEP, [0, 3], timeout_s=1)
    assert multiprocessing.active_children() == []


def test_dead_worker_fails_fast():
    import time
    import pytest
    t0 = time.perf_counter()
    with pytest.raises(RuntimeError):
        run_exact(None, "exact_helpers:no_such_solver", [0], timeout_s=5)
    assert time.perf_counter() - t0 < 60


def test_mace_in_worker_on_compass():
    spec = {"dataset": "compass", "model": "tree", "n_factuals": 1}
    res = run_exact(spec, "mace", [0], timeout_s=120)
    assert res[0][3] == "ok" and res[0][1] is True


def test_mace_worker_from_script_process():
    """Parent imports compare first (as `python compare.py` does); worker must still find MACE's utils."""
    import os
    import subprocess
    import sys
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    code = ("import sys; sys.path.insert(0, r'%s'); import compare\n"
            "from exact_runner import run_exact\n"
            "if __name__ == '__main__':\n"
            "    r = run_exact({'dataset': 'compass', 'model': 'tree', 'n_factuals': 1}, 'mace', [0], 120)\n"
            "    print('STATUS', r[0][3])\n") % here
    out = subprocess.run([sys.executable, "-c", code], cwd=here, capture_output=True, text=True, timeout=300)
    assert "STATUS ok" in out.stdout, out.stderr[-800:]


def test_skip_is_off_by_default():
    res = run_exact(None, SLEEP, [5, 5, 5, 5], timeout_s=1)
    assert [r[3] for r in res] == ["timeout"] * 4


def test_skipped_rows_record_the_timeout():
    res = run_exact(None, SLEEP, [5, 0], timeout_s=1, max_consecutive_timeouts=1)
    assert res[1][3] == "skipped" and res[1][2] == 1.0


def test_prepare_runs_before_the_clock_starts():
    res = run_exact(None, "exact_helpers:slow_prepare_solver", [0], timeout_s=2)
    assert res[0][3] == "ok" and res[0][1] is True


def test_worker_task_gets_the_run_timeout():
    spec = {"dataset": "compass", "model": "tree", "n_factuals": 1}
    res = run_exact(spec, "exact_helpers:timeout_echo_solver", [0], timeout_s=77)
    assert res[0][0] == [77.0]
