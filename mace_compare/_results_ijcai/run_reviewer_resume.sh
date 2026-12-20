#!/usr/bin/env bash
# Resume of run_reviewer_exps.sh, 2026-12-19: the first launch ran inside the editor sandbox, which capped each
# process at ~0.5 core (training 3x slower than the main sweep). Relaunched outside the sandbox; only missing
# (method, seed) runs of rev_genr_*; rev_cheap_* rerun whole (their time column was measured under the cap).
# One chain per part dir (one writer); chains throttled to MAXJOBS.
export PATH="/e/etienne/.venv/Scripts:/usr/bin:$PATH"
export RL_TIMESTEPS=20000 TQDM_DISABLE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
cd /e/etienne/mace_compare
O=_results_ijcai/parts; L=_results_ijcai/logs; C=$L/reviewer.log
MAXJOBS=${MAXJOBS:-8}
guard() { [ "$(df -BG --output=avail /e | tail -1 | tr -dc 0-9)" -ge 5 ] || { echo "[$(date '+%F %T')] STOP: <5 GB free on E:" >> $C; exit 1; }; }
echo "==== reviewer resume start $(date '+%F %T') pid $$" >> $C
# one line per chain: "<part>|<compare.py args>;<compare.py args>;..."
python - > "$L/reviewer_resume.jobs" <<'PY'
import os, pandas as pd
O = "_results_ijcai/parts"
DS = "adult credit compass german bank diabetes heloc".split()
for ds in DS:
    print(f"rev_cheap_{ds}|-d {ds} -m tree forest mlp mlp64 rf100 xgb --methods our_q nice_prox -n 100")
for m in "tree forest mlp mlp64 rf100 xgb".split():
    for ds in DS:
        part = f"rev_genr_{ds}_{m}"
        f = os.path.join(O, part, "compare_per_sample.csv")
        done = set()
        if os.path.exists(f):
            d = pd.read_csv(f, usecols=["method", "seed"]).drop_duplicates()
            done = {(r.method.split("@")[0], int(r.seed)) for r in d.itertuples()}
        cmds = []
        for algo in "ppo a2c dqn ddqn grpo".split():
            miss = [s for s in range(5) if (algo, s) not in done or (f"{algo}_r", s) not in done]
            if miss:
                cmds.append(f"-d {ds} -m {m} --methods {algo} --tag genr --seeds {' '.join(map(str, miss))} -n 100")
        if cmds:
            print(part + "|" + ";".join(cmds))
PY
echo "[$(date '+%F %T')] $(wc -l < "$L/reviewer_resume.jobs") chains" >> $C
while IFS='|' read -r part cmds; do
  while [ "$(jobs -rp | wc -l)" -ge "$MAXJOBS" ]; do sleep 10; done
  guard
  ( IFS=';'; for c in $cmds; do
      IFS=' ' read -r -a args <<< "$c"
      python compare.py "${args[@]}" -o "$O/$part" < /dev/null >> "$L/$part.log" 2>&1; rc=$?
      echo "[$(date '+%F %T')] done $part: $c (exit $rc)" >> $C
    done ) &
done < "$L/reviewer_resume.jobs"
wait
echo "==== reviewer done $(date '+%F %T')" >> $C
