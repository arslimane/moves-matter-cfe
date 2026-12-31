#!/usr/bin/env bash
# Review-4: OCEAN on RF-100 and the scaling grid with the current encoding (half-integer thresholds,
# two-pass snapping) and anytime credit (a valid unproven answer at the limit counts as solved, status
# "incumbent", kept out of the exact reference). 4 jobs x 4 CP-SAT workers on 16 cores.
# Parts are named zr4_* so that the merge (sorted, last wins) puts them after the old scal_* / rev* parts.
set -u
cd /e/etienne/mace_compare
export PATH="/e/etienne/.venv/Scripts:$PATH"
OUT=_results_ijcai
LOG=$OUT/logs/review4.log
export TQDM_DISABLE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OCEAN_WORKERS=4
MAXJOBS=${MAXJOBS:-4}
echo "==== review4 start $(date '+%F %T')" >> $LOG
run() {  # run <name> <args...>
  local name=$1; shift
  python compare.py "$@" -o "$OUT/parts/$name" >> "$OUT/logs/$name.log" 2>&1
  echo "[$(date '+%F %T')] done $name (exit $?)" >> $LOG
}
wait_slot() { while [ "$(jobs -rp | wc -l)" -ge "$MAXJOBS" ]; do sleep 10; done; }
for ds in adult credit heloc diabetes bank compass german; do   # longest first
  wait_slot; run "zr4_ocean_rf100_$ds" -d "$ds" -m rf100 --methods ocean -n 100 &
done
for d in none 8 4; do for t in 200 100 50 10; do for ds in adult credit; do
  wait_slot; run "zr4_scal_${ds}_${t}_$d" -d "$ds" -m "rf:$t:$d" --methods ocean -n 25 --skip-after 3 &
done; done; done
wait
echo "==== review4 done $(date '+%F %T')" >> $LOG
