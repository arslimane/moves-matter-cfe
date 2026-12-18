#!/usr/bin/env bash
# Resume after the 2026-12-13 disk-full stop: missing main runs, then the remaining blocks.
export PATH="/usr/bin:/e/etienne/.venv/Scripts:$PATH"
export RL_TIMESTEPS=20000 TQDM_DISABLE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
cd /e/etienne/mace_compare
echo "resume start $(date '+%F %T') pid $$"
for ds in adult credit compass german bank diabetes heloc; do
  ( bash _results_ijcai/resume_$ds.sh >> _results_ijcai/logs/resume_$ds.log 2>&1
    echo "[$(date +%T)] done resume_$ds (exit $?)" ) &
done
wait
for b in ablation scaling weights mono; do
  [ "$(df -BG --output=avail /e | tail -1 | tr -dc 0-9)" -ge 5 ] || { echo "STOP before $b: <5 GB free on E:"; exit 1; }
  BLOCK=$b bash run_ijcai_sweep.sh
done
echo "chain done $(date '+%F %T')"
