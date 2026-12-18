#!/usr/bin/env bash
# One-time setup: copy adapters into RoboTwin, patch Roll-JEPA, build norm stats / configs / LeRobot dataset.
set -euo pipefail; source "$(dirname "$0")/env.sh"; H=$(cd "$(dirname "$0")/.." && pwd)
cp -r $H/robotwin/policy/tp_roll $H/robotwin/policy/tp_mnv $ROBOTWIN_ROOT/policy/
cp $H/robotwin/script/replay_demo_tp.py $ROBOTWIN_ROOT/script/
(cd $ROBOTWIN_ROOT && cp script/eval_policy.py script/eval_policy_n.py && patch -p1 script/eval_policy_n.py < $H/robotwin/script/eval_policy_n.patch)
python $H/robotwin/script/make_eval_policy_wd.py $ROBOTWIN_ROOT
(cd $ROLL_JEPA_DIR && git apply $H/roll_jepa/roll_jepa_robotwin.patch)
cp $H/roll_jepa/dataloader/robotwin_dataset.py $ROLL_JEPA_DIR/dataloader/
cp $H/roll_jepa/configs/* $ROLL_JEPA_DIR/configs/; cp $H/roll_jepa/scripts/robotwin_stats.py $ROLL_JEPA_DIR/scripts/
mkdir -p $WORK_DIR
(cd $ROLL_JEPA_DIR && python scripts/robotwin_stats.py configs/robotwin_head.yaml)
# MINERVA: one LeRobot dataset per task, then merge into $WORK_DIR/lerobot/robotwin50_clean
for t in $(ls $ROBOTWIN_DATA); do $TP_MNV_PYTHON $H/minerva/build_mnv_dataset.py $t $WORK_DIR/lerobot_parts; done
$TP_MNV_PYTHON $H/minerva/aggregate_mnv.py $WORK_DIR/lerobot_parts $WORK_DIR/lerobot/robotwin50_clean
