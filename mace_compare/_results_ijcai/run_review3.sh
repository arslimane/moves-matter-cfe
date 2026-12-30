#!/usr/bin/env bash
# Experiments for the 2026-12-30 simulated reviews.
#  phase 1 (timing, nothing else heavy running): RGCF-Search and RGCF-Search (9-q) rerun on every main setting
#  phase 2: OCEAN on tree / RF-10 / XGBoost with integer thresholds on half-integers and range-relative snapping
#           (one at a time, memory) || full-reach increment source on the ablation grid and PPO+R
set -u
cd /e/etienne/mace_compare
export PATH="/e/etienne/.venv/Scripts:$PATH"
OUT=_results_ijcai
LOG=$OUT/logs/review3.log
export RL_TIMESTEPS=20000 TQDM_DISABLE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
MAXJOBS=${MAXJOBS:-6}
DATASETS="adult credit compass german bank diabetes heloc"
SEEDS="0 1 2 3 4"
echo "==== review3 start $(date '+%F %T')" >> $LOG

run() {  # run <name> <args...>
  local name=$1; shift
  python compare.py "$@" -o "$OUT/parts/$name" >> "$OUT/logs/$name.log" 2>&1
  echo "[$(date '+%F %T')] done $name (exit $?)" >> $LOG
}

for ds in $DATASETS; do
  while [ "$(jobs -rp | wc -l)" -ge "$MAXJOBS" ]; do sleep 10; done
  run "rev3_search_$ds" -d "$ds" -m tree forest rf100 xgb mlp mlp64 --methods our our_q -n 100 &
done
wait
echo "[$(date '+%F %T')] phase 1 done" >> $LOG

(  # OCEAN queue
  for ds in $DATASETS; do run "rev3_ocean_$ds" -d "$ds" -m tree forest xgb --methods ocean -n 100; done
  echo "[$(date '+%F %T')] ocean queue done" >> $LOG
) &

for ds in $DATASETS; do
  for spec in \
    "rev3_reach_$ds|-d $ds -m forest mlp --methods grid_increment_reach_exh grid_increment_reach_greedy grid_increment_reach_rand --seeds $SEEDS -n 100" \
    "rev3_ppo_reach_$ds|-d $ds -m forest mlp --methods rgcfrl_ppo --source increment_reach --tag src=increment_reach --seeds $SEEDS -n 100"; do
    name=${spec%%|*}; args=${spec#*|}
    while [ "$(jobs -rp | wc -l)" -gt "$MAXJOBS" ]; do sleep 10; done
    run "$name" $args &
  done
done
wait
echo "==== review3 done $(date '+%F %T')" >> $LOG
