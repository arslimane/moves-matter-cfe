#!/usr/bin/env bash
# Detached chain of all IJCAI sweep blocks, in the plan's order.
export PATH="/usr/bin:/e/etienne/.venv/Scripts:$PATH"
cd /e/etienne/mace_compare
echo "chain start $(date '+%F %T') pid $$"
for b in ${BLOCKS:-main ablation scaling weights mono}; do
  BLOCK=$b bash run_ijcai_sweep.sh
done
echo "chain done $(date '+%F %T')"
