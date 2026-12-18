#!/usr/bin/env bash
# Third resume, 2026-12-17: chain2 and its jobs vanished overnight (16/12 22:58 - 17/12 04:09, no traceback, no
# crash event). nohup from the editor's Bash, like chain2 (WMI launch broke multiprocessing). Only the missing runs (progress.md);
# one writer per part dir; final merge rebuilds compare_per_sample.csv from all parts.
export PATH="/e/etienne/.venv/Scripts:/usr/bin:$PATH"
export RL_TIMESTEPS=20000 TQDM_DISABLE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
cd /e/etienne/mace_compare
O=_results_ijcai/parts; L=_results_ijcai/logs; C=$L/chain.log
S="0 1 2 3 4"
GRID=""; for s in uniform quantile all increment hybrid; do for o in exh greedy rand; do GRID="$GRID grid_${s}_${o}"; done; done
guard() { [ "$(df -BG --output=avail /e | tail -1 | tr -dc 0-9)" -ge 5 ] || { echo "[$(date '+%F %T')] STOP: <5 GB free on E:" >> $C; exit 1; }; }
run() {  # run <part> <compare.py args...>
  local p=$1; shift; guard
  python compare.py "$@" -o "$O/$p" >> "$L/$p.log" 2>&1; local rc=$?
  echo "[$(date '+%F %T')] done $p: $* (exit $rc)" >> $C
}
echo "==== resume3 start $(date '+%F %T') pid $$" >> $C
( run abl_grid_bank -d bank -m forest --methods grid_hybrid_greedy grid_hybrid_rand --seeds $S -n 100
  run abl_grid_bank -d bank -m mlp --methods $GRID --seeds $S -n 100 ) &
( run abl_grid_heloc -d heloc -m forest --methods grid_all_greedy grid_all_rand grid_increment_exh grid_increment_greedy \
      grid_increment_rand grid_hybrid_exh grid_hybrid_greedy grid_hybrid_rand --seeds $S -n 100
  run abl_grid_heloc -d heloc -m mlp --methods $GRID --seeds $S -n 100 ) &
( run abl_ngrid5_heloc -d heloc -m forest --methods rgcfrl_ppo --ngrid 5 --tag ngrid=5 --seeds 3 4 -n 100
  run abl_ngrid17_heloc -d heloc -m forest --methods grid_quantile_rand rgcfrl_ppo --ngrid 17 --tag ngrid=17 --seeds $S -n 100 ) &
ABL=$(jobs -p)
( run main_heloc -d heloc -m tree forest rf100 xgb --methods ocean -n 100
  run main_heloc -d heloc -m rf100 xgb --methods mace -n 100 ) &
( run main_adult -d adult -m forest rf100 --methods ocean -n 100 ) &
( run main_credit -d credit -m rf100 --methods ocean -n 100 ) &
wait $ABL
for b in scaling weights mono; do guard; BLOCK=$b bash run_ijcai_sweep.sh >> $C 2>&1; done
wait
python - <<'PY' >> $C 2>&1
import glob, os, pandas as pd
from compare import merge_rows, summarize
out = "_results_ijcai"; target = os.path.join(out, "compare_per_sample.csv")
if os.path.exists(target):
    os.remove(target)  # rebuild: earlier merges may have read a part mid-write
for p in sorted(glob.glob(os.path.join(out, "parts", "*", "compare_per_sample.csv"))):
    merge_rows(target, pd.read_csv(p, keep_default_na=False, na_values=[""]).to_dict("records"))
summarize(pd.read_csv(target, keep_default_na=False, na_values=[""])).to_csv(os.path.join(out, "compare_summary.csv"), index=False)
print("merged ->", target)
PY
echo "==== resume3 done $(date '+%F %T')" >> $C
