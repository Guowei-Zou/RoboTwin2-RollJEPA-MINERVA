# Roll-JEPA 与 MINERVA 在 RoboTwin 2.0 上的结果

[English](README.md) · [Hugging Face 上的检查点、日志和评测视频](https://huggingface.co/Guowei-Zou/RoboTwin2-RollJEPA-MINERVA)

[Roll-JEPA](https://github.com/teee000/Roll-JEPA) 和 [MINERVA](https://github.com/k1000dai/MINERVA) 是两个以任务编号为条件的小型视觉运动策略，作者报告在 LIBERO 上平均成功率约 96%～97%。我们把它们搬到 50 个任务的双臂基准 [RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin) 上训练和评测，公开适配代码、检查点、日志和逐任务结果，供大家讨论。

## 主要结果

RoboTwin 2.0，aloha-agilex 双臂，50 个任务，`demo_clean`（每任务 50 条官方示范，**共 2,500 条**）。每个模型是一个 50 任务共用的策略，1 个训练种子，**每任务评测 20 回合**（官方协议是 100 回合）。

| 模型 | 推理参数量 | LIBERO 平均（作者报告） | **RoboTwin 2.0 平均（我们测，50 任务 × 20 回合）** |
|---|---:|---:|---:|
| MINERVA 10M 档，流匹配头 | 9.79M | 97.45% | **42.1%** |
| Roll-JEPA，头部相机，第 30 轮解冻 | 20.0M | 96.70%（腕部相机） | **27.3%** |
| MINERVA 0.5M 档，L1 头 | 0.565M | 95.75%（带蒸馏） | **19.9%** |
| Roll-JEPA，三相机，第 20 轮解冻 | 20.8M | – | **16.5%** |
| Roll-JEPA，三相机，第 30 轮解冻 | 20.8M | – | **15.3%** |
| MINERVA 1M 档，流匹配头 | 1.03M | 96.75%（带蒸馏） | **13.1%** |

Roll-JEPA 检查点里另含只在训练时用的未来预测器（合计 23.3M / 25.7M）。LIBERO 数字取自两个上游仓库（MINERVA 的 `exp_small_libero/results_*.tsv`，Roll-JEPA 的 README），是另一个基准上的成绩，只作背景参考，不能和右列直接比。

逐任务成功率见 [`results/per_task_success_rate.csv`](results/per_task_success_rate.csv)，文末也有展开表。

### 和 Roll-JEPA 官方 RoboTwin 结果的口径差异

Roll-JEPA 在 [`benchmarks/robotwin`](https://github.com/teee000/Roll-JEPA/blob/HEAD/benchmarks/robotwin/README.md) 报告了 RoboTwin 2.0 上的成绩。**那组数和本仓库不是同一个口径，不能直接比较。**

| | Roll-JEPA 官方页面 | 本仓库 |
|---|---|---|
| 训练数据 | 每任务 50 条 clean + 500 条 randomized，共 **27,500 条** | 每任务 50 条 clean，共 **2,500 条**（少 11 倍） |
| 训练分布 | clean + randomized 混合 | 只有 clean |
| 评测场景 | clean | clean |
| 协议代号 | CR2C | C2C |
| 每任务评测回合 | 页面未写明 | 20 回合（官方协议 100 回合） |
| 成功率 | 86.3% | 27.3%（Roll-JEPA 最好的一版） |
| 代码与权重 | 页面标注 "Code release planned"，尚未公开 | 本仓库与 Hugging Face 全部公开 |

两边的训练数据量和训练分布都不同，所以 86.3% 与 27.3% 之间的差距**不能用来判断任何一方的方法优劣**。本仓库只报告「仅用官方 clean 数据训练、clean 场景评测」这一个口径下的结果。

## 和原配方相比改了什么

| | 原配方（LIBERO） | 这里（RoboTwin 2.0） |
|---|---|---|
| 数据 | 40 个 LIBERO 任务，单臂 | 50 个 RoboTwin 任务，2500 条示范，549,787 帧，双臂 |
| 动作 / 状态 | 7 维 | 14 维绝对关节目标（`joint_action/vector[t+1]`），关节位置控制 |
| Roll-JEPA 输入 | 腕部相机 + 7 维末端位姿 + 任务编号 | 头部相机（或头部加左右腕三相机）+ 14 维关节 + 任务编号 |
| Roll-JEPA 训练 | 官方 `unfreeze30` / `unfreeze20_lr5e-5` 配置 | 超参数不变（45 轮，批 192），只改数据相关项 |
| MINERVA 输入 | 2 个相机 + 状态 + 任务编号 | 3 个相机（头部、左腕、右腕）+ 14 维关节 + 任务编号 |
| MINERVA 训练 | 0.5M、1M 档用 2.75M 老师模型做速度场蒸馏，并给 LIBERO-10 加权；10M 档只加权 | **不蒸馏、不加权**（RoboTwin 上没有老师模型）；结构、步数（10 万 / 9 万 / 9 万）、批 128 不变 |
| MINERVA 推理 | 时间集成，系数 0.01，每次执行 1 步，流匹配噪声温度 0.85 | 相同 |
| Roll-JEPA 推理 | 预测 16 步、执行 9 步 | 相同 |

Roll-JEPA 只改了 4 行（[`roll_jepa/roll_jepa_robotwin.patch`](roll_jepa/roll_jepa_robotwin.patch)），另加一个 RoboTwin 数据加载器。MINERVA 源码没改，只加了数据转换脚本和训练参数。

## 做过的检查

- **评测脚本**：RoboTwin 官方 `script/eval_policy.py`（专家可解性筛选，seed 0，官方步数上限），只把回合数改成可配置（[`robotwin/script/eval_policy_n.patch`](robotwin/script/eval_policy_n.patch)）。
- **动作接口（示范回放）**：不加载模型，把示范里记录的动作经同一个 `take_action(..., "qpos")` 接口放回仿真器，**成功率 94%（5 个任务各 10 条，共 50 条）**，初始关节状态和示范完全一致。见 [`results/demo_replay_check.csv`](results/demo_replay_check.csv)。失败的 3 条没有深查。
- **训练**：6 个运行都跑满了计划步数，损失平稳收敛（[`results/train_loss_*.csv`](results)）。
- **还没做**：没有用同一套流程训一个有公开成绩的 RoboTwin 基线（例如 DP）对照；没有逐像素比对训练和评测时送进模型的图像。

## 需要注意的地方

- **每任务只有 20 回合**，不是 100 回合，单个任务的数字波动大（1 回合 = 5 个百分点）。
- **渲染卡死**：在我们的机器上，`place_fan`、`move_stapler_pad`、`place_mouse_pad` 的部分种子会卡在 `camera.take_picture()`，或报 `vk::ErrorDeviceLost` 崩溃，和策略无关。这几个任务用看门狗评测：卡住就跳过这个种子，换下一个（[`scripts/eval_watchdog.sh`](scripts/eval_watchdog.sh)）。MINERVA 10M 档在 `grab_roller`、`place_dual_shoes` 上也遇到过卡死。所有跳过的种子列在 [`results/watchdog_skipped_seeds.csv`](results/watchdog_skipped_seeds.csv)。每个任务仍是 20 回合，但这些任务上各模型评到的种子不完全相同。
- 每个运行都只有 **1 个训练种子**。
- MINERVA 流匹配头推理时会采样噪声（温度 0.85，torch 种子 1000，同作者评测）；Roll-JEPA 和 MINERVA L1 头是确定性的。
- 两个还解释不了的结果：MINERVA 1M 档（流匹配头）低于 0.5M 档（L1 头）；Roll-JEPA 三相机低于只用头部相机。MINERVA 上游的消融显示 1M 档去掉蒸馏后 LIBERO 成绩变化不大（`abl_nodistill50`：96.85%），所以第一个现象不能简单归因于没有蒸馏。

欢迎在 Issues 里讨论和提建议。

## 目录

```
results/              逐任务成功率、跳过的种子、示范回放检查、训练损失曲线
robotwin/policy/      给 RoboTwin eval_policy.py 用的 tp_roll、tp_mnv 策略接口
robotwin/script/      eval_policy_n.patch、make_eval_policy_wd.py（续跑并跳过卡死种子）、replay_demo_tp.py
roll_jepa/            RoboTwin 数据加载器、配置、归一化统计脚本、Roll-JEPA 的 4 行补丁
minerva/              RoboTwin 转 LeRobot v3.0 数据集的脚本和合并脚本
scripts/              安装、训练、评测、看门狗、示范回放
```

## 复现

1. 准备 RoboTwin 2.0、[Roll-JEPA](https://github.com/teee000/Roll-JEPA)（我们用的代码除 README 外与提交 `511aa34` 相同）、[MINERVA](https://github.com/k1000dai/MINERVA)（提交 `64c3cc8`），以及 Hugging Face 数据集 `TianxingChen/RoboTwin2.0` 里的 `aloha-agilex_clean_50` 示范。
2. `cp scripts/env.example.sh scripts/env.sh`，改好路径，运行 `bash scripts/setup.sh`。
3. 训练：`bash scripts/train_roll.sh head` 或 `bash scripts/train_minerva.sh s10m_flow`（每个运行用一张 A800）。
4. 评测：`bash scripts/eval_watchdog.sh mnv mnv_s10m_flow 090000 adjust_bottle 20`（或 `roll roll_head_u30 45 ...`）。

表中用的检查点：Roll-JEPA 的 `checkpoint_epoch_45.pt`；MINERVA 0.5M 档第 100000 步，1M 和 10M 档第 090000 步。都在 [Hugging Face](https://huggingface.co/Guowei-Zou/RoboTwin2-RollJEPA-MINERVA) 上（下载需申请）。

<details>
<summary>逐任务成功率（每任务 20 回合）</summary>

| 任务 | MINERVA-10M-flow | RollJEPA-head-u30 | MINERVA-0.5M-L1 | RollJEPA-cam3-u20 | RollJEPA-cam3-u30 | MINERVA-1M-flow |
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
| **平均** | **42.1%** | **27.3%** | **19.9%** | **16.5%** | **15.3%** | **13.1%** |
</details>

## 致谢和许可证

Roll-JEPA（teee000/Roll-JEPA，写作时仓库里没有许可证文件）、MINERVA（k1000dai/MINERVA，Apache-2.0）、RoboTwin 2.0（MIT）。本仓库只包含我们自己写的适配代码和小补丁，上游代码请从原仓库获取。本仓库代码以 MIT 许可证发布。
