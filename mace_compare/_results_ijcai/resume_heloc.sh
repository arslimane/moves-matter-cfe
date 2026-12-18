#!/usr/bin/env bash
cd /e/etienne/mace_compare
[ "$(df -BG --output=avail /e | tail -1 | tr -dc 0-9)" -ge 5 ] || { echo "[$(date +%T)] STOP: <5 GB free on E:"; exit 1; }
python compare.py -d heloc -m tree forest rf100 xgb --methods mace ocean -n 100 -o _results_ijcai/parts/main_heloc
