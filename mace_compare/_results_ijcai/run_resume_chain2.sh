#!/usr/bin/env bash
# Second resume, 2026-12-16, after the 14/12 session end killed run_resume_chain.sh (bash fork 0xC000026B at logoff).
# Venvs repointed to uv Pythons under this account (pyvenv.cfg.bak-sarbaoui01 = old). Remaining main runs = exact
# solvers on adult/credit/bank/heloc (make_resume.py, per-model factual counts); ablation runs alongside them.
export PATH="/e/etienne/.venv/Scripts:/usr/bin:$PATH"
export RL_TIMESTEPS=20000 TQDM_DISABLE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
cd /e/etienne/mace_compare
guard() { [ "$(df -BG --output=avail /e | tail -1 | tr -dc 0-9)" -ge 5 ] || { echo "STOP before $1: <5 GB free on E: $(date '+%F %T')"; exit 1; }; }
echo "resume2 start $(date '+%F %T') pid $$"
for ds in adult credit bank heloc; do
  ( bash _results_ijcai/resume_$ds.sh >> _results_ijcai/logs/resume_$ds.log 2>&1
    echo "[$(date '+%F %T')] done resume_$ds (exit $?)" ) &
done
guard ablation; MAXJOBS=5 BLOCK=ablation bash run_ijcai_sweep.sh
wait
for b in scaling weights mono; do guard $b; BLOCK=$b bash run_ijcai_sweep.sh; done
echo "chain2 done $(date '+%F %T')"
