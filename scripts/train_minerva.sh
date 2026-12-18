#!/usr/bin/env bash
# Train MINERVA (tinyflow) on RoboTwin 2.0. Usage: train_minerva.sh <t05_l1|t1m_flow|s10m_flow>
# Architecture, steps, batch size and logging copied from the authors' exp_small_libero scripts.
# Differences: RoboTwin data; num_tasks 40->50; no teacher distillation and no LIBERO-10 upweighting.
set -euo pipefail; source "$(dirname "$0")/env.sh"
TIER=$1; RUN=mnv_$TIER
case $TIER in
  t05_l1) ARCH="--policy.n_obs_steps=2 --policy.share_adaln=true --policy.mlp_ratio=2 --policy.head_type=mixer --policy.cnn_depthwise=true --policy.cnn_blocks_per_stage=2 --policy.hidden_dim=96 --policy.cond_dim=96 --policy.num_heads=4 --policy.num_layers=4 --policy.cnn_widths=[32,64,112,160] --policy.num_keypoints=48 --policy.vision_feature_dim=96 --policy.task_embed_dim=32 --policy.state_feature_dim=32 --policy.timestep_embed_dim=48 --policy.objective=l1"
          COMMON="--steps=100000 --batch_size=128 --num_workers=16 --log_freq=2000 --save_freq=25000" ;;
  t1m_flow) ARCH="--policy.n_obs_steps=2 --policy.share_adaln=true --policy.mlp_ratio=2 --policy.head_type=mixer --policy.cnn_depthwise=true --policy.cnn_blocks_per_stage=2 --policy.hidden_dim=128 --policy.cond_dim=128 --policy.num_heads=4 --policy.num_layers=4 --policy.cnn_widths=[40,80,160,224] --policy.num_keypoints=64 --policy.vision_feature_dim=128 --policy.task_embed_dim=48 --policy.state_feature_dim=48 --policy.timestep_embed_dim=64"
          COMMON="--steps=90000 --batch_size=128 --num_workers=24 --log_freq=1000 --save_freq=30000" ;;
  s10m_flow) ARCH="--policy.n_obs_steps=2 --policy.hidden_dim=288 --policy.cond_dim=288 --policy.num_heads=8 --policy.num_layers=4 --policy.cnn_widths=[48,96,192,288] --policy.num_keypoints=96 --policy.vision_feature_dim=192"
          COMMON="--steps=90000 --batch_size=128 --num_workers=24 --log_freq=1000 --save_freq=30000" ;;
  *) echo "unknown tier $TIER"; exit 2 ;;
esac
cd $MINERVA_DIR
.venv/bin/lerobot-train --policy.type=tinyflow --policy.push_to_hub=false \
  --dataset.repo_id=tp/robotwin50_clean --dataset.root=$WORK_DIR/lerobot/robotwin50_clean --dataset.video_backend=torchcodec \
  --output_dir=$WORK_DIR/runs/$RUN --job_name=$RUN --policy.num_tasks=50 --policy.progress_aux_weight=0.05 \
  $ARCH $COMMON --wandb.enable=false
