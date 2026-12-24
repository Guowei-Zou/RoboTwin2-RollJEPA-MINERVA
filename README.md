# Roll-JEPA and MINERVA on RoboTwin 2.0

[中文说明](README_zh.md) · [Checkpoints, logs and evaluation videos on Hugging Face](https://huggingface.co/Guowei-Zou/RoboTwin2-RollJEPA-MINERVA)

Two small, task-ID-conditioned visuomotor policies that report about 96%–97% average success on LIBERO, [Roll-JEPA](https://github.com/teee000/Roll-JEPA) and [MINERVA](https://github.com/k1000dai/MINERVA), trained and evaluated on the 50-task bimanual [RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin) benchmark. We share the adaptation code, checkpoints, logs and per-task results for discussion.

## Main result

RoboTwin 2.0, aloha-agilex, 50 tasks, `demo_clean` (50 official demonstrations per task, **2,500 in total**), one multi-task policy per model, one training seed, **20 evaluation episodes per task** (the official protocol uses 100).

| Model | Params | LIBERO avg (reported by the authors) | **RoboTwin 2.0 avg (ours, 50 tasks × 20 episodes)** |
|---|---:|---:|---:|
| MINERVA 10M, flow head | 9.79M | 97.45% | **42.1%** |
| Roll-JEPA, head camera, unfreeze@30 | 20.0M | 96.70% (wrist camera) | **27.3%** |
| MINERVA 0.5M, L1 head | 0.565M | 95.75% (with distillation) | **19.9%** |
| Roll-JEPA, 3 cameras, unfreeze@20 | 20.8M | – | **16.5%** |
| Roll-JEPA, 3 cameras, unfreeze@30 | 20.8M | – | **15.3%** |
| MINERVA 1M, flow head | 1.03M | 96.75% (with distillation) | **13.1%** |

Params are inference parameters; Roll-JEPA checkpoints also hold the training-only future predictor (23.3M / 25.7M in total). LIBERO numbers come from the upstream repositories (`exp_small_libero/results_*.tsv` of MINERVA, README of Roll-JEPA). They are on a different benchmark and are listed only for context, not as a direct comparison.

Per-task numbers: [`results/per_task_success_rate.csv`](results/per_task_success_rate.csv) (also expanded below).

### How this differs from the official Roll-JEPA RoboTwin numbers

Roll-JEPA reports RoboTwin 2.0 results on its [`benchmarks/robotwin`](https://github.com/teee000/Roll-JEPA/blob/HEAD/benchmarks/robotwin/README.md) page. **Those numbers and ours are not the same protocol and must not be compared directly.**

| | Official Roll-JEPA page | This repository |
|---|---|---|
| Training data | 50 clean + 500 randomized demos per task, **27,500 total** | 50 clean demos per task, **2,500 total** (11× fewer) |
| Training distribution | clean + randomized | clean only |
| Evaluation scenes | clean | clean |
| Protocol name | CR2C | C2C |
| Episodes per task | not stated on the page | 20 (official protocol: 100) |
| Success | 86.3% | 27.3% (our best Roll-JEPA run) |
| Code and weights | page states "Code release planned", not yet public | fully public here and on Hugging Face |

The two sides differ in both the amount and the distribution of training data, so the gap between 86.3% and 27.3% **says nothing about the merits of either method**. This repository reports a single protocol: trained on official clean demos only, evaluated on clean scenes.

## What we changed relative to the original recipes

| | Original (LIBERO) | Here (RoboTwin 2.0) |
|---|---|---|
| Data | 40 LIBERO tasks, single arm | 50 RoboTwin tasks, 2,500 demos, 549,787 frames, bimanual |
| Action / state | 7-D | 14-D absolute joint targets (`joint_action/vector[t+1]`), qpos control |
| Roll-JEPA inputs | wrist camera + 7-D EEF pose + task ID | head camera (or head + two wrist cameras) + 14-D joints + task ID |
| Roll-JEPA training | official `unfreeze30` / `unfreeze20_lr5e-5` configs | same hyper-parameters (45 epochs, batch 192), data fields changed only |
| MINERVA inputs | 2 cameras + state + task ID | 3 cameras (head, left, right) + 14-D joints + task ID |
| MINERVA training | 0.5M and 1M use velocity distillation from a 2.75M teacher and LIBERO-10 loss upweighting; 10M uses upweighting only | **no distillation, no upweighting** (no RoboTwin teacher); architecture, steps (100k / 90k / 90k), batch 128 unchanged |
| MINERVA inference | temporal ensembling, coeff 0.01, n_action_steps 1, flow noise temperature 0.85 | same |
| Roll-JEPA inference | predict 16, execute 9 | same |

Roll-JEPA code changes are a 4-line patch ([`roll_jepa/roll_jepa_robotwin.patch`](roll_jepa/roll_jepa_robotwin.patch)) plus a new RoboTwin dataloader. MINERVA source is unmodified; only a dataset converter and training flags were added.

## Sanity checks

- **Evaluation script.** RoboTwin's official `script/eval_policy.py` (expert-solvability filtering, seed 0, official step limits). The only change makes `test_num` configurable ([`robotwin/script/eval_policy_n.patch`](robotwin/script/eval_policy_n.patch)).
- **Action interface (demo replay).** Recorded demo actions replayed through the same `take_action(..., "qpos")` call, no model: **94% success (47/50 demos, 5 tasks × 10 demos)**, initial joint state matches the demo exactly. See [`results/demo_replay_check.csv`](results/demo_replay_check.csv). The 3 failed replays were not investigated.
- **Training.** All six runs finished the planned steps and the losses converge smoothly ([`results/train_loss_*.csv`](results)).
- **Not yet checked:** we have not trained a RoboTwin baseline with a published score (e.g. DP) through the same pipeline, and we have not compared training-time and eval-time image tensors numerically.

## Known caveats

- **20 episodes per task**, not 100, so per-task numbers have large variance (one episode = 5 points).
- **Rendering hangs.** On our machines some seeds of `place_fan`, `move_stapler_pad`, `place_mouse_pad` hang in `camera.take_picture()` or crash with `vk::ErrorDeviceLost`, independent of the policy. We evaluated these with a watchdog that skips the hanging seed and moves to the next one ([`scripts/eval_watchdog.sh`](scripts/eval_watchdog.sh)); MINERVA 10M also hit hangs on `grab_roller` and `place_dual_shoes`. All skipped seeds are listed in [`results/watchdog_skipped_seeds.csv`](results/watchdog_skipped_seeds.csv). Every task still has 20 evaluated episodes, but the seed sets of these tasks differ slightly between models.
- **Single training seed** for every run.
- MINERVA flow heads sample noise at inference (temperature 0.85, torch seed 1000 as in the authors' eval); Roll-JEPA and the MINERVA L1 head are deterministic.
- Two results we cannot explain yet: MINERVA 1M (flow) is below 0.5M (L1), and Roll-JEPA with three cameras is below the head-camera-only model. The upstream MINERVA ablation reports that removing distillation at 1M changes LIBERO success little (`abl_nodistill50`: 96.85%), so missing distillation alone does not obviously explain the first one.

Discussion and suggestions are welcome in the Issues.

## Repository layout

```
results/              per-task success, skipped seeds, demo replay check, training loss curves
robotwin/policy/      tp_roll and tp_mnv policy wrappers for RoboTwin's eval_policy.py
robotwin/script/      eval_policy_n.patch, make_eval_policy_wd.py (resume + skip hanging seed), replay_demo_tp.py
roll_jepa/            RoboTwin dataloader, configs, norm-stat script, 4-line patch for Roll-JEPA
minerva/              RoboTwin -> LeRobot v3.0 converter and merger
scripts/              setup, training, evaluation, watchdog, demo replay
```

## Reproduce

1. Get RoboTwin 2.0, [Roll-JEPA](https://github.com/teee000/Roll-JEPA) (our copy is identical to commit `511aa34` apart from the README) and [MINERVA](https://github.com/k1000dai/MINERVA) (commit `64c3cc8`), and the `aloha-agilex_clean_50` demos from the Hugging Face dataset `TianxingChen/RoboTwin2.0`.
2. `cp scripts/env.example.sh scripts/env.sh`, edit paths, run `bash scripts/setup.sh`.
3. Train: `bash scripts/train_roll.sh head` or `bash scripts/train_minerva.sh s10m_flow` (each run used one A800 GPU).
4. Evaluate: `bash scripts/eval_watchdog.sh mnv mnv_s10m_flow 090000 adjust_bottle 20` (or `roll roll_head_u30 45 ...`).

Checkpoints used for the table: Roll-JEPA `checkpoint_epoch_45.pt`; MINERVA step 100000 (0.5M) and 090000 (1M, 10M). They are on [Hugging Face](https://huggingface.co/Guowei-Zou/RoboTwin2-RollJEPA-MINERVA) (access request required).

<details>
<summary>Per-task success rate (20 episodes per task)</summary>

| Task | MINERVA-10M-flow | RollJEPA-head-u30 | MINERVA-0.5M-L1 | RollJEPA-cam3-u20 | RollJEPA-cam3-u30 | MINERVA-1M-flow |
|---|---:|---:|---:|---:|---:|---:|
| adjust_bottle | 95% | 85% | 60% | 25% | 10% | 60% |
| beat_block_hammer | 65% | 30% | 30% | 0% | 0% | 5% |
| blocks_ranking_rgb | 10% | 0% | 0% | 0% | 0% | 0% |
| blocks_ranking_size | 5% | 0% | 0% | 0% | 0% | 0% |
| click_alarmclock | 40% | 10% | 30% | 10% | 10% | 15% |
| click_bell | 80% | 20% | 30% | 10% | 0% | 15% |
| dump_bin_bigbin | 85% | 75% | 40% | 10% | 15% | 25% |
| grab_roller | 100% | 90% | 75% | 80% | 70% | 65% |
| handover_block | 45% | 5% | 35% | 15% | 0% | 0% |
| handover_mic | 100% | 75% | 95% | 40% | 50% | 20% |
| hanging_mug | 5% | 0% | 0% | 0% | 0% | 0% |
| lift_pot | 40% | 40% | 10% | 80% | 65% | 0% |
| move_can_pot | 35% | 10% | 15% | 0% | 0% | 0% |
| move_pillbottle_pad | 35% | 0% | 0% | 0% | 0% | 0% |
| move_playingcard_away | 35% | 35% | 25% | 5% | 10% | 15% |
| move_stapler_pad | 0% | 0% | 0% | 0% | 0% | 0% |
| open_laptop | 70% | 40% | 45% | 50% | 45% | 30% |
| open_microwave | 15% | 0% | 20% | 20% | 5% | 45% |
| pick_diverse_bottles | 50% | 20% | 10% | 0% | 5% | 10% |
| pick_dual_bottles | 40% | 40% | 20% | 25% | 20% | 20% |
| place_a2b_left | 30% | 0% | 5% | 0% | 10% | 0% |
| place_a2b_right | 15% | 10% | 0% | 0% | 0% | 0% |
| place_bread_basket | 20% | 20% | 0% | 25% | 25% | 10% |
| place_bread_skillet | 30% | 20% | 5% | 30% | 10% | 0% |
| place_burger_fries | 75% | 65% | 20% | 85% | 70% | 0% |
| place_can_basket | 25% | 15% | 10% | 10% | 30% | 5% |
| place_cans_plasticbox | 60% | 45% | 5% | 40% | 25% | 5% |
| place_container_plate | 75% | 80% | 45% | 5% | 5% | 25% |
| place_dual_shoes | 0% | 0% | 0% | 5% | 5% | 0% |
| place_empty_cup | 35% | 25% | 5% | 0% | 5% | 10% |
| place_fan | 10% | 0% | 0% | 0% | 0% | 0% |
| place_mouse_pad | 10% | 0% | 0% | 0% | 0% | 0% |
| place_object_basket | 50% | 20% | 15% | 15% | 25% | 5% |
| place_object_scale | 10% | 0% | 0% | 0% | 0% | 0% |
| place_object_stand | 40% | 20% | 40% | 15% | 10% | 0% |
| place_phone_stand | 10% | 5% | 0% | 0% | 10% | 0% |
| place_shoe | 20% | 15% | 0% | 0% | 0% | 5% |
| press_stapler | 80% | 60% | 30% | 25% | 20% | 50% |
| put_bottles_dustbin | 25% | 15% | 5% | 10% | 10% | 0% |
| put_object_cabinet | 30% | 35% | 45% | 0% | 5% | 0% |
| rotate_qrcode | 30% | 5% | 0% | 0% | 0% | 0% |
| scan_object | 15% | 25% | 0% | 5% | 0% | 5% |
| shake_bottle | 100% | 90% | 95% | 55% | 90% | 80% |
| shake_bottle_horizontally | 100% | 90% | 80% | 60% | 60% | 80% |
| stack_blocks_three | 10% | 0% | 0% | 0% | 0% | 0% |
| stack_blocks_two | 50% | 10% | 5% | 0% | 0% | 0% |
| stack_bowls_three | 35% | 50% | 0% | 25% | 15% | 0% |
| stack_bowls_two | 85% | 65% | 10% | 30% | 20% | 15% |
| stamp_seal | 15% | 0% | 0% | 0% | 0% | 5% |
| turn_switch | 65% | 5% | 35% | 15% | 10% | 30% |
| **Average** | **42.1%** | **27.3%** | **19.9%** | **16.5%** | **15.3%** | **13.1%** |
</details>

## Credits and licenses

Roll-JEPA (teee000/Roll-JEPA, no license file at the time of writing), MINERVA (k1000dai/MINERVA, Apache-2.0), RoboTwin 2.0 (MIT). This repository contains only our own adapter code and small patches; please get the upstream code from the original repositories. Our code is released under the MIT license.
