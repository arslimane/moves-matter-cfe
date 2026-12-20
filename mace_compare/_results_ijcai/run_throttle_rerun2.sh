#!/usr/bin/env bash
# Recovery of run_throttle_rerun.sh, 2026-12-20: 7 exact-solver jobs died (exit 139/127) around 21:00-00:55 with up to
# 7 big-forest solver jobs in parallel, and the driver script died before its merge. Likely memory exhaustion
# (32 GB RAM, 6 GB pagefile; unproven). Re-runs only the missing method runs, MAXJOBS 4, and logs free memory.
export PATH="/e/etienne/.venv/Scripts:/usr/bin:$PATH"
export RL_TIMESTEPS=20000 TQDM_DISABLE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
cd /e/etienne/mace_compare
O=_results_ijcai/parts; L=_results_ijcai/logs; C=$L/rerun.log; M=$L/rerun_mem.log
MAXJOBS=${MAXJOBS:-4}
echo "==== rerun2 start $(date '+%F %T') pid $$" >> $C
( while true; do echo "$(date '+%F %T') $(grep -E 'MemFree|MemAvailable|SwapFree' /proc/meminfo | tr -s ' ' | tr '\n' ' ')" >> $M; sleep 120; done ) &
MEMPID=$!
job() {  # job <part> <compare.py args...>
  local p=$1; shift
  while [ "$(jobs -rp | wc -l)" -gt "$MAXJOBS" ]; do sleep 10; done  # -gt: the memory logger is a job too
  ( python compare.py "$@" -o "$O/$p" < /dev/null >> "$L/$p.log" 2>&1; rc=$?
    echo "[$(date '+%F %T')] done $p: $* (exit $rc)" >> $C ) &
}
S="--seeds 0 1 2 3 4 -n 25 --skip-after 3"
job scal_adult_100_8    -d adult -m rf:100:8    --methods ocean $S
job scal_adult_200_4    -d adult -m rf:200:4    --methods mace ocean $S
job scal_adult_100_none -d adult -m rf:100:none --methods ocean $S
job rerun_main_heloc_ocean_rf100  -d heloc  -m rf100 --methods ocean -n 100
job rerun_main_adult_ocean_rf100  -d adult  -m rf100 --methods ocean -n 100
job rerun_main_credit_ocean_rf100 -d credit -m rf100 --methods ocean -n 100
job rerun_main_heloc_mace_rf100   -d heloc  -m rf100 --methods mace -n 100
while [ "$(jobs -rp | wc -l)" -gt 1 ]; do sleep 30; done
kill $MEMPID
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
