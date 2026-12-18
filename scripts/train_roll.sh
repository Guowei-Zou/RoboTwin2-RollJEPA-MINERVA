#!/usr/bin/env bash
# Train Roll-JEPA on RoboTwin 2.0 (50 tasks, demo_clean). Usage: train_roll.sh <head|cam3|cam3_u20>
set -euo pipefail; source "$(dirname "$0")/env.sh"
CFG=$1; RUN=roll_${CFG}; [ $CFG = head ] && RUN=roll_head_u30; [ $CFG = cam3 ] && RUN=roll_cam3_u30
cd $ROLL_JEPA_DIR
python -u train_roll_jepa.py --config configs/robotwin_$CFG.yaml --save_dir $WORK_DIR/runs --run_name $RUN
