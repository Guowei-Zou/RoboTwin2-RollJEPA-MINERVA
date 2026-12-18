"""tp_1215 回放检查：把官方示范里的动作（joint_action/vector[t+1]）原样经评测同一个接口
TASK_ENV.take_action(action, action_type="qpos") 放回仿真器，看任务是否成功。不加载任何模型。
环境搭建部分照搬 script/eval_policy_n.py 的 main()；场景种子取示范目录 seed.txt 的第 i 个。
用法（在 rt 目录下）：python script/replay_demo_tp.py <任务名> <示范根目录> <回放条数> <结果json>
"""
import sys, os, json, time
sys.path.append("./"); sys.path.append("./policy"); sys.path.append("./description/utils")
import numpy as np, yaml, h5py
from envs import CONFIGS_PATH
import importlib

task, root, n, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
with open("./task_config/demo_clean.yml") as f:
    args = yaml.load(f.read(), Loader=yaml.FullLoader)
args["task_name"] = task; args["task_config"] = "demo_clean"; args["ckpt_setting"] = "replay"
et = args.get("embodiment")
with open(os.path.join(CONFIGS_PATH, "_embodiment_config.yml")) as f:
    emb = yaml.load(f.read(), Loader=yaml.FullLoader)
with open(CONFIGS_PATH + "_camera_config.yml") as f:
    cam = yaml.load(f.read(), Loader=yaml.FullLoader)
hc = args["camera"]["head_camera_type"]
args["head_camera_h"] = cam[hc]["h"]; args["head_camera_w"] = cam[hc]["w"]
assert len(et) == 1
rf = emb[et[0]]["file_path"]
args["left_robot_file"] = rf; args["right_robot_file"] = rf; args["dual_arm_embodied"] = True
with open(os.path.join(rf, "config.yml")) as f:
    ec = yaml.load(f.read(), Loader=yaml.FullLoader)
args["left_embodiment_config"] = ec; args["right_embodiment_config"] = ec
args["eval_video_log"] = False; args["policy_name"] = "tp_replay"
args["eval_mode"] = True; args["render_freq"] = 0

d = os.path.join(root, task, "aloha-agilex_clean_50")
seeds = [int(x) for x in open(os.path.join(d, "seed.txt")).read().split()]
print(f"[replay] task={task} 示范种子前10个={seeds[:10]} 共{len(seeds)}个", flush=True)
env = getattr(importlib.import_module(f"envs.{task}"), task)()
res = []
for i in range(n):
    with h5py.File(os.path.join(d, "data", f"episode{i}.hdf5"), "r") as f:
        vec = f["joint_action/vector"][:].astype(np.float64)
    t0 = time.time()
    env.setup_demo(now_ep_num=i, seed=seeds[i], is_test=True, **args)
    err0 = float(np.abs(np.asarray(env.get_obs()["joint_action"]["vector"]) - vec[0]).max())
    succ = False; steps = 0
    for t in range(1, len(vec)):
        if env.take_action_cnt >= env.step_lim:
            break
        env.get_obs()  # 与评测循环一致：每步先取观测再执行动作
        env.take_action(vec[t], action_type="qpos"); steps += 1
        if env.eval_success:
            succ = True; break
    if not succ:  # 动作放完后再用最后一个目标多保持几步，给判定留时间（评测时策略也会继续输出）
        for _ in range(20):
            if env.take_action_cnt >= env.step_lim or env.eval_success:
                break
            env.get_obs(); env.take_action(vec[-1], action_type="qpos")
        succ = bool(env.eval_success)
    env.close_env(clear_cache=((i + 1) % 5 == 0))
    r = dict(episode=i, seed=seeds[i], frames=len(vec), steps=steps, step_lim=int(env.step_lim),
             init_state_err=round(err0, 5), success=bool(succ), sec=round(time.time() - t0, 1))
    res.append(r); print("[replay]", json.dumps(r, ensure_ascii=False), flush=True)
    json.dump(dict(task=task, results=res), open(out, "w"), ensure_ascii=False, indent=1)
print(f"[replay] {task} 成功 {sum(r['success'] for r in res)}/{len(res)}", flush=True)
