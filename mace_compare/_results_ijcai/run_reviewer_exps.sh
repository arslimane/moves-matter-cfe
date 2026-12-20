#!/usr/bin/env bash
# Reviewer-requested controls, 2026-12-19 (progress.md). New part dirs only (rev_*); one writer per part dir.
#   our_q      RGCF-Search with its scan restricted to the 9-quantile pool the policies use
#   nice_prox  NICE with optimization="proximity" (main table uses its default, sparsity)
#   <algo>@genr / <algo>_r@genr  generic-space policies, raw and after RGCF refinement, one training run
export PATH="/e/etienne/.venv/Scripts:/usr/bin:$PATH"
export RL_TIMESTEPS=20000 TQDM_DISABLE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
cd /e/etienne/mace_compare
O=_results_ijcai/parts; L=_results_ijcai/logs; C=$L/reviewer.log
MAXJOBS=7
DATASETS="adult credit compass german bank diabetes heloc"
guard() { [ "$(df -BG --output=avail /e | tail -1 | tr -dc 0-9)" -ge 5 ] || { echo "[$(date '+%F %T')] STOP: <5 GB free on E:" >> $C; exit 1; }; }
job() {  # job <part> <compare.py args...>, throttled to MAXJOBS
  local p=$1; shift
  while [ "$(jobs -rp | wc -l)" -ge "$MAXJOBS" ]; do sleep 10; done
  guard
  ( python compare.py "$@" -o "$O/$p" >> "$L/$p.log" 2>&1; rc=$?
    echo "[$(date '+%F %T')] done $p (exit $rc)" >> $C ) &
}
echo "==== reviewer start $(date '+%F %T') pid $$" >> $C
for ds in $DATASETS; do
  job "rev_cheap_$ds" -d "$ds" -m tree forest mlp mlp64 rf100 xgb --methods our_q nice_prox -n 100
done
for m in tree forest mlp mlp64 rf100 xgb; do for ds in $DATASETS; do
  job "rev_genr_${ds}_$m" -d "$ds" -m "$m" --methods ppo a2c dqn ddqn grpo --tag genr --seeds 0 1 2 3 4 -n 100
done; done
wait
echo "==== reviewer done $(date '+%F %T')" >> $C
