#!/usr/bin/env bash
# Full benchmark sweep. MACE only on tree/forest (no MLP: SMT encoding hangs).
# Checkpoints to _results/ after each invocation.
set -u
cd "$(dirname "$0")"

LOCK="_results/.benchmark.lock"
if [ -e "$LOCK" ] && kill -0 "$(cat "$LOCK" 2>/dev/null)" 2>/dev/null; then
  echo "benchmark already running (PID $(cat "$LOCK")); exiting."; exit 0
fi
echo $$ > "$LOCK"
trap 'rm -f "$LOCK"' EXIT

export RL_TIMESTEPS=${RL_TIMESTEPS:-20000}
N=${N:-20}
DATASETS=${DATASETS:-"compass german diabetes bank adult credit"}
NONMACE="our dice certifai ppo a2c dqn ddqn grpo rgcfrl_ppo rgcfrl_a2c rgcfrl_dqn rgcfrl_ddqn rgcfrl_grpo"

for ds in $DATASETS; do
  echo "############ DATASET: $ds ($(date +%H:%M:%S)) ############"
  python compare.py -d "$ds" -m tree forest mlp --methods $NONMACE -n "$N" -o _results
  echo "-------- $ds MACE ($(date +%H:%M:%S)) --------"
  python compare.py -d "$ds" -m tree forest --methods mace -n "$N" -o _results
done
echo "############ DONE ($(date +%H:%M:%S)) ############"
