"""MINERVA（tinyflow）策略服务进程：在 MINERVA 自己的 Python 3.12 环境里运行，经本机套接字给 RoboTwin 评测进程出动作。
推理协议按原作者主结果（EXPERIMENTS.md 第 3 节的 TE 协议）：bid_samples=1、n_action_steps=1、
temporal_ensemble_coeff=0.01；流匹配头另设 noise_temperature=0.85，L1 头没有这个参数。
用法：python mnv_server.py <pretrained_model 目录> <套接字路径> <任务名>
"""
import sys
from multiprocessing.connection import Listener

import numpy as np
import torch

from lerobot.configs import PreTrainedConfig
from lerobot.policies import make_pre_post_processors
from lerobot.policies.tinyflow.modeling_tinyflow import TinyflowPolicy

path, sock, task = sys.argv[1:4]
torch.manual_seed(1000)  # 原作者评测种子
cfg = PreTrainedConfig.from_pretrained(path)
cfg.pretrained_path = path
cfg.device = "cuda"
cfg.bid_samples = 1
cfg.n_action_steps = 1
cfg.temporal_ensemble_coeff = 0.01
if cfg.objective == "flow":
    cfg.noise_temperature = 0.85
policy = TinyflowPolicy.from_pretrained(path, config=cfg)
policy.to("cuda").eval()
pre, post = make_pre_post_processors(
    policy_cfg=cfg, pretrained_path=path,
    preprocessor_overrides={"device_processor": {"device": "cuda"}},
)
assert task in cfg.task_to_index, (task, list(cfg.task_to_index)[:5])
cams = [k for k in cfg.input_features if k.startswith("observation.images.")]
print(f"[mnv_server] ckpt={path} task={task} task_index={cfg.task_to_index[task]} objective={cfg.objective} "
      f"cams={cams} n_action_steps={cfg.n_action_steps} te={cfg.temporal_ensemble_coeff} "
      f"noise_temperature={cfg.noise_temperature}", flush=True)

with Listener(sock, family="AF_UNIX") as listener, listener.accept() as conn:
    conn.send({"ok": True, "cams": cams})
    while True:
        msg = conn.recv()
        if msg["cmd"] == "close":
            break
        if msg["cmd"] == "reset":
            policy.reset()
            conn.send({"ok": True})
            continue
        h, w = msg["hw"]
        obs = {"task": [task]}
        for cam in cams:
            img = np.frombuffer(msg["images"][cam.split(".")[-1]], dtype=np.uint8).reshape(h, w, 3)
            obs[cam] = torch.from_numpy(img.copy()).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        obs["observation.state"] = torch.tensor(msg["state"], dtype=torch.float32).unsqueeze(0)
        with torch.inference_mode():
            action = post(policy.select_action(pre(obs)))
        conn.send({"action": action[0].float().cpu().tolist()})
