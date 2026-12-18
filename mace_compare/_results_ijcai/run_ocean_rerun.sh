#!/usr/bin/env bash
# 2026-12-16: OCEAN rerun after the constant-column and float32-split fixes (progress.md).
# Each dataset waits until nothing else writes its part dir; final merge after chain2 is done.
export PATH="/e/etienne/.venv/Scripts:/usr/bin:$PATH"
export TQDM_DISABLE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
cd /e/etienne/mace_compare
L=_results_ijcai/logs
run() {
  python compare.py -d "$1" -m tree forest rf100 --methods ocean -n 100 -o "_results_ijcai/parts/main_$1" >> "$L/rerun_ocean_$1.log" 2>&1
  echo "[$(date '+%F %T')] done rerun_ocean_$1 (exit $?)" >> "$L/chain.log"
}
( for ds in german compass diabetes; do run "$ds"; done ) &
for ds in adult credit bank heloc; do
  ( until grep -q "done resume_$ds " "$L/chain.log"; do sleep 300; done; run "$ds" ) &
done
wait
until grep -q "chain2 done" "$L/chain.log"; do sleep 300; done
python - <<'PY'
import glob, os, pandas as pd
from compare import merge_rows, summarize
out = "_results_ijcai"; target = os.path.join(out, "compare_per_sample.csv")
for p in sorted(glob.glob(os.path.join(out, "parts", "*", "compare_per_sample.csv"))):
    merge_rows(target, pd.read_csv(p, keep_default_na=False, na_values=[""]).to_dict("records"))
summarize(pd.read_csv(target, keep_default_na=False, na_values=[""])).to_csv(os.path.join(out, "compare_summary.csv"), index=False)
print("merged ->", target)
PY
echo "[$(date '+%F %T')] ocean rerun + final merge done" >> "$L/chain.log"
