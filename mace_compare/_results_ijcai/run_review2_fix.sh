#!/usr/bin/env bash
# Reruns after the 2026-12-29 OCEAN-XGBoost snapping fix and a file-lock crash: waits for review2 to finish.
set -u
cd /e/etienne/mace_compare
export PATH="/e/etienne/.venv/Scripts:$PATH" RL_TIMESTEPS=20000 TQDM_DISABLE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
OUT=_results_ijcai; LOG=$OUT/logs/review2.log
until grep -q "ocean queue done" $LOG; do sleep 60; done
run() { local name=$1; shift; python compare.py "$@" -o "$OUT/parts/$name" >> "$OUT/logs/$name.log" 2>&1; echo "[$(date '+%F %T')] done $name (exit $?)" >> $LOG; }
run rev2_ppo_ufull_adult -d adult -m forest mlp --methods rgcfrl_ppo --source uniform_full --tag src=uniform_full --seeds 0 1 2 3 4 -n 100 &
for ds in adult credit; do run "rev2_ocean_xgb_$ds" -d "$ds" -m xgb --methods ocean -n 100; done
wait
echo "==== review2 fix done $(date '+%F %T')" >> $LOG
