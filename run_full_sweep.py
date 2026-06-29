# Phase 2 orchestrator: train + generate + score every method on every dataset.
import os
import subprocess
import sys
import time

# wipe stale MLP-era checkpoints so every method retrains cleanly against FastKAN
for d in ("ppo_models", "a2c_models", "dqn_models", "double_dqn_models"):
    if os.path.isdir(d):
        for f in os.listdir(d):
            os.remove(os.path.join(d, f))
        print(f"cleared {d}/")

PY = sys.executable  # ensure we use the venv Python, not the system one
CMDS = [
    ("PPO (standard + custom)",   [PY, "-W", "ignore", "benchmark_with_custom_policy.py", "--policy", "both"]),
    ("A2C",                       [PY, "-W", "ignore", "run_a2c.py"]),
    ("DQN",                       [PY, "-W", "ignore", "run_dqn.py"]),
    ("Double-DQN",                [PY, "-W", "ignore", "run_double_dqn.py"]),
    ("MACE (re-run vs FastKAN)",  [PY, "-W", "ignore", "run_mace.py"]),
]

os.makedirs("logs", exist_ok=True)
env = {**os.environ, "TF_CPP_MIN_LOG_LEVEL": "3", "TF_ENABLE_ONEDNN_OPTS": "0",
       "PYTHONWARNINGS": "ignore"}
summary = []
for label, cmd in CMDS:
    log = os.path.join("logs", label.split()[0].lower().replace("-", "_") + ".log")
    print(f"\n>>> {label}  (log: {log})")
    t0 = time.perf_counter()
    with open(log, "w", encoding="utf-8") as f:
        rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
    dt = time.perf_counter() - t0
    print(f"<<< {label}: exit={rc}, took {dt/60:.1f} min")
    summary.append((label, rc, round(dt, 1)))

print("\n=== sweep summary ===")
for s in summary:
    print(s)
