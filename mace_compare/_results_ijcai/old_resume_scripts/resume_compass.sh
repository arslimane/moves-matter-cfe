#!/usr/bin/env bash
cd /e/etienne/mace_compare
[ "$(df -BG --output=avail /e | tail -1 | tr -dc 0-9)" -ge 5 ] || { echo "[$(date +%T)] STOP: <5 GB free on E:"; exit 1; }
python compare.py -d compass -m mlp64 --methods ddqn --seeds 2 3 4 -n 100 -o _results_ijcai/parts/main_compass
[ "$(df -BG --output=avail /e | tail -1 | tr -dc 0-9)" -ge 5 ] || { echo "[$(date +%T)] STOP: <5 GB free on E:"; exit 1; }
python compare.py -d compass -m mlp64 --methods grpo rgcfrl_ppo rgcfrl_a2c rgcfrl_dqn rgcfrl_ddqn rgcfrl_grpo --seeds 0 1 2 3 4 -n 100 -o _results_ijcai/parts/main_compass
[ "$(df -BG --output=avail /e | tail -1 | tr -dc 0-9)" -ge 5 ] || { echo "[$(date +%T)] STOP: <5 GB free on E:"; exit 1; }
python compare.py -d compass -m rf100 --methods our dice dice_genetic certifai nice --seeds 0 -n 100 -o _results_ijcai/parts/main_compass
[ "$(df -BG --output=avail /e | tail -1 | tr -dc 0-9)" -ge 5 ] || { echo "[$(date +%T)] STOP: <5 GB free on E:"; exit 1; }
python compare.py -d compass -m rf100 --methods cfrl ppo a2c dqn ddqn grpo rgcfrl_ppo rgcfrl_a2c rgcfrl_dqn rgcfrl_ddqn rgcfrl_grpo --seeds 0 1 2 3 4 -n 100 -o _results_ijcai/parts/main_compass
[ "$(df -BG --output=avail /e | tail -1 | tr -dc 0-9)" -ge 5 ] || { echo "[$(date +%T)] STOP: <5 GB free on E:"; exit 1; }
python compare.py -d compass -m xgb --methods our dice dice_genetic certifai nice --seeds 0 -n 100 -o _results_ijcai/parts/main_compass
[ "$(df -BG --output=avail /e | tail -1 | tr -dc 0-9)" -ge 5 ] || { echo "[$(date +%T)] STOP: <5 GB free on E:"; exit 1; }
python compare.py -d compass -m xgb --methods cfrl ppo a2c dqn ddqn grpo rgcfrl_ppo rgcfrl_a2c rgcfrl_dqn rgcfrl_ddqn rgcfrl_grpo --seeds 0 1 2 3 4 -n 100 -o _results_ijcai/parts/main_compass
[ "$(df -BG --output=avail /e | tail -1 | tr -dc 0-9)" -ge 5 ] || { echo "[$(date +%T)] STOP: <5 GB free on E:"; exit 1; }
python compare.py -d compass -m tree forest rf100 xgb --methods mace ocean -n 100 -o _results_ijcai/parts/main_compass
