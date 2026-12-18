#!/usr/bin/env bash
# Evaluate one checkpoint on one RoboTwin task with the official eval loop (demo_clean, seed 0).
# Usage: eval.sh roll <run> <epoch> <task> [episodes=20]
#        eval.sh mnv  <run> <step, e.g. 090000> <task> [episodes=20]
# Uses script/eval_policy_wd.py when TP_WD_STATE is set (see eval_watchdog.sh), else script/eval_policy_n.py.
set -uo pipefail; source "$(dirname "$0")/env.sh"
KIND=$1; RUN=$2; CK=$3; TASK=$4; N=${5:-20}
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
SCRIPT=script/eval_policy_n.py; [ -n "${TP_WD_STATE:-}" ] && SCRIPT=script/eval_policy_wd.py
cd $ROBOTWIN_ROOT
if [ $KIND = roll ]; then
  exec python $SCRIPT --config policy/tp_roll/deploy_policy.yml --overrides --task_name $TASK --task_config demo_clean \
    --ckpt_setting ${RUN}_e${CK}_n$N --seed 0 --policy_name tp_roll \
    --roll_config $WORK_DIR/runs/$RUN/config_roll_jepa.yaml --roll_ckpt $WORK_DIR/runs/$RUN/checkpoint_epoch_$CK.pt --test_num $N
else
  exec python $SCRIPT --config policy/tp_mnv/deploy_policy.yml --overrides --task_name $TASK --task_config demo_clean \
    --ckpt_setting ${RUN}_${CK}_n$N --seed 0 --policy_name tp_mnv \
    --mnv_ckpt $WORK_DIR/runs/$RUN/checkpoints/$CK/pretrained_model --test_num $N
fi
