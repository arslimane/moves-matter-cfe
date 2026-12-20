#!/usr/bin/env bash
# Recovery 2, 2026-12-20 05:35. OCEAN on big forests takes 13+ GB per solve (commit limit 37.8 GB): rerun2 hit
# 36.5 GB with two OCEAN solves and was stopped. Here OCEAN runs strictly one at a time; MACE (~0.4 GB) alongside.
# scal_adult_100_none (OCEAN) is still running from rerun2 as PID $1; the OCEAN queue waits for it.
export PATH="/e/etienne/.venv/Scripts:/usr/bin:$PATH"
export RL_TIMESTEPS=20000 TQDM_DISABLE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
cd /e/etienne/mace_compare
O=_results_ijcai/parts; L=_results_ijcai/logs; C=$L/rerun.log; M=$L/rerun_mem.log
WAITPID=${1:-}
echo "==== rerun3 start $(date '+%F %T') pid $$ (waiting for pid $WAITPID)" >> $C
( while true; do echo "$(date '+%F %T') $(grep -E 'MemFree|SwapFree' /proc/meminfo | tr -s ' ' | tr '\n' ' ')" >> $M; sleep 120; done ) &
MEMPID=$!
run() {  # run <part> <compare.py args...>
  local p=$1; shift
  python compare.py "$@" -o "$O/$p" < /dev/null >> "$L/$p.log" 2>&1; local rc=$?
  echo "[$(date '+%F %T')] done $p: $* (exit $rc)" >> $C
}
S="--seeds 0 1 2 3 4 -n 25 --skip-after 3"
( run rerun_main_heloc_mace_rf100 -d heloc -m rf100 --methods mace -n 100 ) &
MACEPID=$!
( if [ -n "$WAITPID" ]; then while tasklist //FI "PID eq $WAITPID" //NH | grep -q python; do sleep 20; done; fi
  echo "[$(date '+%F %T')] scal_adult_100_none (rerun2 survivor) finished" >> $C
  run scal_adult_200_4 -d adult -m rf:200:4 --methods mace ocean $S
  run scal_adult_100_8 -d adult -m rf:100:8 --methods ocean $S ) &
OCEANPID=$!
wait $MACEPID $OCEANPID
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
