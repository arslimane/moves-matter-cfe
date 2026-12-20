#!/usr/bin/env bash
# Re-run of the 2026-12-17 resume's runs that ran under Windows power throttling (see backup_throttled_2026-12-19/).
# Starts only after the reviewer runs finish, so the exact solvers get the cores they had in the main sweep.
# Main exact reruns write to new parts rerun_main_* (merged after main_*); scal_* are re-run in place (same args as
# run_ijcai_sweep.sh BLOCK=scaling). Ends with a full rebuild of compare_per_sample.csv from all parts.
export PATH="/e/etienne/.venv/Scripts:/usr/bin:$PATH"
export RL_TIMESTEPS=20000 TQDM_DISABLE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
cd /e/etienne/mace_compare
O=_results_ijcai/parts; L=_results_ijcai/logs; C=$L/rerun.log
MAXJOBS=${MAXJOBS:-7}  # main sweep ran 7 chains at once
echo "==== rerun queued $(date '+%F %T') pid $$" >> $C
until grep -q "==== reviewer done" $L/reviewer.log && grep -q "==== cheap2 done" $L/reviewer.log; do sleep 60; done
echo "==== rerun start $(date '+%F %T')" >> $C
guard() { [ "$(df -BG --output=avail /e | tail -1 | tr -dc 0-9)" -ge 5 ] || { echo "[$(date '+%F %T')] STOP: <5 GB free on E:" >> $C; exit 1; }; }
job() {  # job <part> <compare.py args...>
  local p=$1; shift
  while [ "$(jobs -rp | wc -l)" -ge "$MAXJOBS" ]; do sleep 10; done
  guard
  ( python compare.py "$@" -o "$O/$p" < /dev/null >> "$L/$p.log" 2>&1; rc=$?
    echo "[$(date '+%F %T')] done $p: $* (exit $rc)" >> $C ) &
}
# longest first: these time out on most factuals (~100 x 200 s)
job rerun_main_heloc_ocean_rf100 -d heloc -m rf100 --methods ocean -n 100
job rerun_main_heloc_mace_rf100  -d heloc -m rf100 --methods mace -n 100
job rerun_main_adult_ocean_rf100 -d adult -m rf100 --methods ocean -n 100
job rerun_main_credit_ocean_rf100 -d credit -m rf100 --methods ocean -n 100
job rerun_main_adult_ocean_forest -d adult -m forest --methods ocean -n 100
job rerun_main_heloc_ocean_tf    -d heloc -m tree forest --methods ocean -n 100
for ds in adult credit; do
  for t in 200 100 50 10; do for d in none 8 4; do
    job "scal_${ds}_${t}_$d" -d "$ds" -m "rf:$t:$d" --methods our rgcfrl_ppo mace ocean --seeds 0 1 2 3 4 -n 25 --skip-after 3
  done; done
done
wait
python - <<'PY' >> $C 2>&1
import glob, os, pandas as pd
from compare import merge_rows, summarize
out = "_results_ijcai"; target = os.path.join(out, "compare_per_sample.csv")
if os.path.exists(target):
    os.remove(target)
for p in sorted(glob.glob(os.path.join(out, "parts", "*", "compare_per_sample.csv"))):  # rerun_main_* sorts after main_*
    merge_rows(target, pd.read_csv(p, keep_default_na=False, na_values=[""]).to_dict("records"))
summarize(pd.read_csv(target, keep_default_na=False, na_values=[""])).to_csv(os.path.join(out, "compare_summary.csv"), index=False)
print("merged ->", target)
PY
echo "==== rerun done $(date '+%F %T')" >> $C
