#!/usr/bin/env bash
# eval.sh with a watchdog. On our machines a few RoboTwin seeds hang forever inside camera.take_picture()
# (or crash with vk::ErrorDeviceLost) for place_fan / move_stapler_pad / place_mouse_pad, independent of the policy.
# If neither the log nor the state file changes for TP_WD_TIMEOUT seconds (default 420), the eval is killed and
# restarted; it resumes from the state file and skips the seed it was on. Skipped seeds: results/watchdog_skipped_seeds.csv.
# Usage: same arguments as eval.sh
set -uo pipefail; source "$(dirname "$0")/env.sh"
KIND=$1; RUN=$2; CK=$3; TASK=$4; N=${5:-20}
D=$WORK_DIR/logs/eval/${KIND}_${RUN}_${CK}_n$N; mkdir -p $D
export TP_WD_STATE=$D/$TASK.wdstate.json
LOG=$D/$TASK.log; TO=${TP_WD_TIMEOUT:-420}; WL=$D/$TASK.wd.log
mt() { stat -c %Y "$1" 2>/dev/null || echo 0; }
for TRY in $(seq 1 12); do
  echo "$(date -Is) start #$TRY" >> $WL; ST=$(date +%s)
  bash "$(dirname "$0")/eval.sh" "$@" >> $LOG 2>&1 &
  PID=$!
  while kill -0 $PID 2>/dev/null; do
    sleep 30
    A=$(mt $LOG); B=$(mt $TP_WD_STATE); L=$ST; [ $A -gt $L ] && L=$A; [ $B -gt $L ] && L=$B
    if [ $(( $(date +%s) - L )) -gt $TO ]; then
      echo "$(date -Is) no progress for $TO s, restarting" >> $WL
      pkill -9 -P $PID; kill -9 $PID; sleep 20; break
    fi
  done
  wait $PID; RC=$?
  if [ $RC -eq 0 ] && grep -q '"done": true' $TP_WD_STATE 2>/dev/null; then echo "$(date -Is) done" >> $WL; exit 0; fi
  sleep 10
done
exit 1
