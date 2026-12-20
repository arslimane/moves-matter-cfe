#!/usr/bin/env bash
# Clean-timing rerun of rev_cheap_* (our_q, nice_prox), 2026-12-19: earlier runs were parked on the E-cores by
# Windows power throttling; compare.py now opts out (full_speed). Waits for the resume's own cheap chains (one writer).
export PATH="/e/etienne/.venv/Scripts:/usr/bin:$PATH"
export TQDM_DISABLE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
cd /e/etienne/mace_compare
O=_results_ijcai/parts; L=_results_ijcai/logs; C=$L/reviewer.log
until grep -q "done rev_cheap_bank" $C && grep -q "done rev_cheap_heloc" $C; do sleep 30; done
for ds in compass german adult credit diabetes bank heloc; do
  python compare.py -d $ds -m tree forest mlp mlp64 rf100 xgb --methods our_q nice_prox -n 100 -o $O/rev_cheap_$ds < /dev/null >> $L/rev_cheap_$ds.log 2>&1
  echo "[$(date '+%F %T')] done cheap2 $ds (exit $?)" >> $C
done
echo "==== cheap2 done $(date '+%F %T')" >> $C
