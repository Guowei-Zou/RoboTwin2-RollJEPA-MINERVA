#!/usr/bin/env bash
# Sanity check of the action interface: replay recorded demo actions through TASK_ENV.take_action(..., "qpos"), no model.
# Usage: replay_demo.sh <task> [n_demos=10]
set -euo pipefail; source "$(dirname "$0")/env.sh"
mkdir -p $WORK_DIR/logs/replay; cd $ROBOTWIN_ROOT
python script/replay_demo_tp.py $1 $ROBOTWIN_DATA ${2:-10} $WORK_DIR/logs/replay/$1.json
