#!/usr/bin/env bash
# Launch the 6 BC -> PPO runs in two lanes that run in the background (they survive closing the terminal).
#   bash adriana_stuff/run_all.sh 100000      # budget per run (default 100000)
# Progress:  tail -n 3 adriana_stuff/lane1.log adriana_stuff/lane2.log
# Each lane finishes its seed-0 run first, then seed 1, then seed 2, so partial results stay balanced over A and B.
set -u
cd "$(dirname "$0")/.."
STEPS="${1:-100000}"
run() { venv/bin/python -m adriana_stuff.train_bc_ppo --env "$1" --seed "$2" --total-steps "$STEPS"; }
nohup bash -c "$(declare -f run); STEPS=$STEPS; run A 0; run B 1; run A 2" > adriana_stuff/lane1.log 2>&1 &
nohup bash -c "$(declare -f run); STEPS=$STEPS; run B 0; run A 1; run B 2" > adriana_stuff/lane2.log 2>&1 &
sleep 1
echo "launched 2 lanes, $STEPS steps per run. Check progress with:"
echo "  tail -n 3 adriana_stuff/lane1.log adriana_stuff/lane2.log"
