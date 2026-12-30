#!/usr/bin/env bash
# Experiments for the 2026-12-21 review comments.
#  light queue (parallel): our_both, NICE+R (both modes), uniform_full grid, PPO+R on increment / uniform_full
#  OCEAN queue (one at a time, memory): OCEAN on XGBoost, then full-speed reruns of OCEAN on RF-100 (heloc, adult, credit)
set -u
cd /e/etienne/mace_compare
export PATH="/e/etienne/.venv/Scripts:$PATH"
OUT=_results_ijcai
LOG=$OUT/logs/review2.log
export RL_TIMESTEPS=20000 TQDM_DISABLE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
MAXJOBS=${MAXJOBS:-6}
DATASETS="adult credit compass german bank diabetes heloc"
SEEDS="0 1 2 3 4"
echo "==== review2 start $(date '+%F %T')" >> $LOG

run() {  # run <name> <args...>
  local name=$1; shift
  python compare.py "$@" -o "$OUT/parts/$name" >> "$OUT/logs/$name.log" 2>&1
  echo "[$(date '+%F %T')] done $name (exit $?)" >> $LOG
}

(  # OCEAN queue
  for ds in $DATASETS; do run "rev2_ocean_xgb_$ds" -d "$ds" -m xgb --methods ocean -n 100; done
  for ds in heloc adult credit; do run "rev2_ocean_rf100_$ds" -d "$ds" -m rf100 --methods ocean -n 100; done
  echo "[$(date '+%F %T')] ocean queue done" >> $LOG
) &

for ds in $DATASETS; do
  for spec in \
    "rev2_methods_$ds|-d $ds -m tree forest rf100 xgb mlp mlp64 --methods our_both nice_r nice_prox_r -n 100" \
    "rev2_ufull_$ds|-d $ds -m forest mlp --methods grid_uniform_full_exh grid_uniform_full_greedy grid_uniform_full_rand --seeds $SEEDS -n 100" \
    "rev2_ppo_increment_$ds|-d $ds -m forest mlp --methods rgcfrl_ppo --source increment --tag src=increment --seeds $SEEDS -n 100" \
    "rev2_ppo_ufull_$ds|-d $ds -m forest mlp --methods rgcfrl_ppo --source uniform_full --tag src=uniform_full --seeds $SEEDS -n 100"; do
    name=${spec%%|*}; args=${spec#*|}
    while [ "$(jobs -rp | wc -l)" -gt "$MAXJOBS" ]; do sleep 10; done
    run "$name" $args &
  done
done
wait
echo "==== review2 done $(date '+%F %T')" >> $LOG
