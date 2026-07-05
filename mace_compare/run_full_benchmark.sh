#!/usr/bin/env bash
# Full benchmark rerun to populate the new plausibility + train_time columns.
#
# MACE is run ONLY on tree/forest: its SMT encoding of an MLP is intractable and
# hangs with no timeout (that is why mlp/mace never appears in the results). All
# other methods run on tree/forest/mlp.
#
# Two invocations per dataset (non-MACE, then MACE) so progress is checkpointed to
# _results/ after each (compare.py dedups on dataset/model/method/sample, keeping
# the latest rows).
set -u
cd "$(dirname "$0")"

# single-instance guard: if another run holds the lock, exit immediately.
LOCK="_results/.benchmark.lock"
if [ -e "$LOCK" ] && kill -0 "$(cat "$LOCK" 2>/dev/null)" 2>/dev/null; then
  echo "benchmark already running (PID $(cat "$LOCK")); exiting."; exit 0
fi
echo $$ > "$LOCK"
trap 'rm -f "$LOCK"' EXIT

export RL_TIMESTEPS=${RL_TIMESTEPS:-20000}
N=${N:-20}
# datasets to run (compass, german already checkpointed; override via $DATASETS)
DATASETS=${DATASETS:-"diabetes bank adult credit"}
NONMACE="our dice certifai ppo a2c dqn ddqn grpo rgcfrl_ppo rgcfrl_a2c rgcfrl_dqn rgcfrl_ddqn rgcfrl_grpo"

for ds in $DATASETS; do
  echo "############ DATASET: $ds ($(date +%H:%M:%S)) ############"
  python compare.py -d "$ds" -m tree forest mlp --methods $NONMACE -n "$N" -o _results
  echo "-------- $ds MACE (tree/forest only) ($(date +%H:%M:%S)) --------"
  python compare.py -d "$ds" -m tree forest --methods mace -n "$N" -o _results
done
echo "############ FULL BENCHMARK DONE ($(date +%H:%M:%S)) ############"
