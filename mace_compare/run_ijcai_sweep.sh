#!/usr/bin/env bash
# IJCAI-27 sweeps (spec: docs/superpowers/specs/2026-12-12-rgcf-ijcai27-design.md).
#   BLOCK=main|ablation|scaling|weights|mono bash run_ijcai_sweep.sh
# Jobs run in parallel (MAXJOBS), each checkpointing to its own $OUT/parts/<job>/ after every
# method/seed; a final merge writes $OUT/compare_per_sample.csv and $OUT/compare_summary.csv.
# Re-running a block recomputes its jobs; the seed-aware merge keeps the newest row per key.
set -u
cd "$(dirname "$0")"

BLOCK=${BLOCK:?set BLOCK=main|ablation|scaling|weights|mono}
OUT=${OUT:-_results_ijcai}
mkdir -p "$OUT/parts" "$OUT/logs"
LOCK="$OUT/.$BLOCK.lock"
if [ -e "$LOCK" ] && kill -0 "$(cat "$LOCK" 2>/dev/null)" 2>/dev/null; then
  echo "block $BLOCK already running (PID $(cat "$LOCK")); exiting."; exit 0
fi
echo $$ > "$LOCK"
trap 'rm -f "$LOCK"' EXIT

export RL_TIMESTEPS=${RL_TIMESTEPS:-20000}
export TQDM_DISABLE=1  # alibi/SB3 progress bars flood the logs
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} MKL_NUM_THREADS=${MKL_NUM_THREADS:-2}
MAXJOBS=${MAXJOBS:-8}
N=${N:-100}
SEEDS=${SEEDS:-"0 1 2 3 4"}
# rf100/xgb: spec rule drops them to 3 seeds if one PPO training exceeds 10 min (see log header)
SEEDS_HEAVY=${SEEDS_HEAVY:-$SEEDS}
DATASETS=${DATASETS:-"adult credit compass german bank diabetes heloc"}
LIGHT=${LIGHT:-"tree forest mlp mlp64"}
HEAVY=${HEAVY:-"rf100 xgb"}
NONEXACT="our dice dice_genetic certifai nice cfrl ppo a2c dqn ddqn grpo \
rgcfrl_ppo rgcfrl_a2c rgcfrl_dqn rgcfrl_ddqn rgcfrl_grpo"
GRID=""
for s in uniform quantile all increment hybrid; do for o in exh greedy rand; do GRID="$GRID grid_${s}_${o}"; done; done

echo "#### BLOCK=$BLOCK start $(date '+%F %T') N=$N SEEDS='$SEEDS' SEEDS_HEAVY='$SEEDS_HEAVY' RL_TIMESTEPS=$RL_TIMESTEPS"

job() {  # job <name> <compare.py args...>: one background compare.py run, throttled to MAXJOBS
  local name=$1; shift
  while [ "$(jobs -rp | wc -l)" -ge "$MAXJOBS" ]; do sleep 5; done
  ( python compare.py "$@" -o "$OUT/parts/$name" >> "$OUT/logs/$name.log" 2>&1; rc=$?  # $(date) would reset $?
    echo "[$(date +%T)] done $name (exit $rc)" ) &
}

case "$BLOCK" in
main)
  for ds in $DATASETS; do
    # one job per dataset: its runs are sequential so they share one part directory safely
    (
      o="$OUT/parts/main_$ds"; log="$OUT/logs/main_$ds.log"
      python compare.py -d "$ds" -m $LIGHT --methods $NONEXACT --seeds $SEEDS -n "$N" -o "$o" >> "$log" 2>&1
      python compare.py -d "$ds" -m $HEAVY --methods $NONEXACT --seeds $SEEDS_HEAVY -n "$N" -o "$o" >> "$log" 2>&1
      python compare.py -d "$ds" -m tree forest $HEAVY --methods mace ocean -n "$N" -o "$o" >> "$log" 2>&1
      # spec: MACE on MLPs gets 10 factuals and the 3-timeouts-in-a-row rule; main exact runs never skip
      python compare.py -d "$ds" -m mlp mlp64 --methods mace -n "$((N < 10 ? N : 10))" --skip-after 3 -o "$o" >> "$log" 2>&1
      echo "[$(date +%T)] done main_$ds"
    ) &
  done ;;
ablation)
  for ds in $DATASETS; do
    job "abl_grid_$ds" -d "$ds" -m forest mlp --methods $GRID --seeds $SEEDS -n "$N"
    for src in uniform quantile all hybrid; do
      job "abl_ppo_${src}_$ds" -d "$ds" -m forest mlp --methods rgcfrl_ppo --source "$src" --tag "src=$src" --seeds $SEEDS -n "$N"
    done
    for g in 5 17; do
      job "abl_ngrid${g}_$ds" -d "$ds" -m forest --methods our grid_quantile_exh grid_quantile_greedy grid_quantile_rand rgcfrl_ppo \
        --ngrid "$g" --tag "ngrid=$g" --seeds $SEEDS -n "$N"
    done
  done ;;
scaling)
  for ds in ${SCALING_DATASETS:-adult credit}; do
    for t in 10 50 100 200; do for d in 4 8 none; do
      job "scal_${ds}_${t}_$d" -d "$ds" -m "rf:$t:$d" --methods our rgcfrl_ppo mace ocean --seeds $SEEDS \
        -n "${SCALING_N:-25}" --skip-after 3
    done; done
  done ;;
weights)
  # defaults (our_method.RGCF): w_valid=1.0 w_prox=0.30 w_spars=0.20 w_plaus=0.20
  for ds in ${WEIGHTS_DATASETS:-adult diabetes}; do
    for i in 0 1 2 3; do for f in 0.5 2; do
      w=$(python -c "w=[1.0,0.30,0.20,0.20]; w[$i]*=$f; print(','.join(map(str,w)))")
      name=$(echo "wv wp ws wl" | cut -d' ' -f$((i + 1)))
      export RGCF_WEIGHTS="$w"  # job forks inside, so the background run inherits it
      job "w_${name}x${f}_$ds" -d "$ds" -m forest --methods our rgcfrl_ppo --tag "w=${name}x$f" --seeds 0 -n "$N"
      unset RGCF_WEIGHTS
    done; done
  done ;;
mono)
  python monotonicity_check.py -n "${MONO_N:-200}" -o "$OUT" > "$OUT/logs/mono.log" 2>&1 ;;
*) echo "unknown BLOCK=$BLOCK"; exit 1 ;;
esac
wait

python - "$OUT" <<'EOF'
import glob, os, sys
import pandas as pd
from compare import merge_rows, summarize
out = sys.argv[1]
target = os.path.join(out, "compare_per_sample.csv")
for p in sorted(glob.glob(os.path.join(out, "parts", "*", "compare_per_sample.csv"))):
    merge_rows(target, pd.read_csv(p, keep_default_na=False, na_values=[""]).to_dict("records"))
if os.path.exists(target):
    summarize(pd.read_csv(target, keep_default_na=False, na_values=[""])).to_csv(
        os.path.join(out, "compare_summary.csv"), index=False)
    print("merged ->", target)
EOF
echo "#### BLOCK=$BLOCK done $(date '+%F %T')"
grep -l "Traceback" "$OUT"/logs/*.log 2>/dev/null | sed 's/^/TRACEBACK in /'
