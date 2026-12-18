"""Write resume_<ds>.sh: compare.py calls for the main-block runs missing from parts/main_<ds>.
One-off recovery after the 2026-12-13 disk-full stop; mirrors run_ijcai_sweep.sh BLOCK=main."""
import glob
import os
from collections import defaultdict

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
N = 100
MODELS = ["tree", "forest", "mlp", "mlp64", "rf100", "xgb"]
NONEXACT = ("our dice dice_genetic certifai nice cfrl ppo a2c dqn ddqn grpo "
            "rgcfrl_ppo rgcfrl_a2c rgcfrl_dqn rgcfrl_ddqn rgcfrl_grpo").split()
SEEDED = set(NONEXACT) - {"our", "dice", "dice_genetic", "certifai", "nice"}
GUARD = ('[ "$(df -BG --output=avail /e | tail -1 | tr -dc 0-9)" -ge 5 ] || '
         '{ echo "[$(date +%T)] STOP: <5 GB free on E:"; exit 1; }')

for ds in "adult credit compass german bank diabetes heloc".split():
    part = os.path.join(HERE, "parts", f"main_{ds}")
    d = pd.read_csv(os.path.join(part, "compare_per_sample.csv"), keep_default_na=False, na_values=[""])
    n = d.groupby(["model", "method", "seed"]).size()
    nfac_m = d[d.method == "our"].groupby("model").size()  # factual count differs per model (german: 35-84)
    calls = defaultdict(list)  # (model, seeds) -> methods
    for m in MODELS:
        for meth in NONEXACT:
            seeds = tuple(s for s in (range(5) if meth in SEEDED else [0]) if n.get((m, meth, s), 0) < nfac_m.get(m, N))
            if seeds:
                calls[(m, seeds)].append(meth)
    o = f"_results_ijcai/parts/main_{ds}"
    lines = ["#!/usr/bin/env bash", "cd /e/etienne/mace_compare"]
    for (m, seeds), meths in calls.items():
        lines += [GUARD, f"python compare.py -d {ds} -m {m} --methods {' '.join(meths)} "
                         f"--seeds {' '.join(map(str, seeds))} -n {N} -o {o}"]
    exact = [m for m in ["tree", "forest", "rf100", "xgb"]
             if any(n.get((m, me, 0), 0) < nfac_m.get(m, N) for me in ("mace", "ocean"))]
    if exact:
        lines += [GUARD, f"python compare.py -d {ds} -m {' '.join(exact)} --methods mace ocean -n {N} -o {o}"]
    mlp = [m for m in ["mlp", "mlp64"] if n.get((m, "mace", 0), 0) == 0]
    if mlp:
        lines += [GUARD, f"python compare.py -d {ds} -m {' '.join(mlp)} --methods mace -n 10 --skip-after 3 -o {o}"]
    with open(os.path.join(HERE, f"resume_{ds}.sh"), "w", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    print(ds, (len(lines) - 2) // 2, "calls")
