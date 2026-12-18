"""Roll-JEPA 在 RoboTwin 官方评测脚本 script/eval_policy.py 下的策略接口。
推理逻辑照搬 Roll-JEPA 的 eval_roll_jepa.py：一次预测 16 步动作，执行前 action_execution_horizon（9）步后重新预测；
观测 = 当前帧相机图像（缩放到 224×224，与训练同一函数）+ 14 维关节向量 + 任务编号；动作 = 14 维绝对关节目标（qpos 控制）。
"""
import os
import sys
from collections import deque

import numpy as np
import torch

ROLL_CODE = os.environ["TP_ROLL_CODE"]  # 打过补丁的 Roll-JEPA 代码目录


class RollPolicy:
    def __init__(self, usr_args):
        if ROLL_CODE not in sys.path:
            sys.path.insert(0, ROLL_CODE)
        from omegaconf import OmegaConf
        from models.policy import create_jepa_model
        from utils.image_preprocess_roll_jepa import resize_rgb

        self.resize_rgb = resize_rgb
        self.config = OmegaConf.load(usr_args["roll_config"])
        checkpoint = torch.load(usr_args["roll_ckpt"], map_location="cpu", weights_only=False)
        self.task_names = list(checkpoint["task_names"])
        self.task_id = self.task_names.index(usr_args["task_name"])
        self.device = torch.device("cuda")
        self.use_bf16 = torch.cuda.is_bf16_supported()
        self.model = create_jepa_model(self.config, self.task_names, self.config.dataset.norm_stats_path)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device, torch.float32).eval()
        self.camera_names = tuple(self.config.dataset.camera_names)
        self.image_size = tuple(self.config.dataset.image_size)
        self.horizon = int(self.config.inference.action_execution_horizon)
        self.queue = deque()
        print(f"[tp_roll] ckpt={usr_args['roll_ckpt']} epoch={checkpoint['epoch']} task={usr_args['task_name']} "
              f"task_id={self.task_id} cameras={self.camera_names} horizon={self.horizon}", flush=True)

    def plan(self, observation):
        for camera in self.camera_names:
            rgb = observation["observation"][camera]["rgb"]
            assert rgb.dtype == np.uint8 and rgb.ndim == 3 and rgb.shape[2] == 3, (camera, rgb.dtype, rgb.shape)
        assert np.asarray(observation["joint_action"]["vector"]).shape == (14,)
        images = np.stack([
            np.ascontiguousarray(
                self.resize_rgb(observation["observation"][camera]["rgb"], self.image_size).transpose(2, 0, 1)
            )
            for camera in self.camera_names
        ])
        pixel_values = torch.from_numpy(images).unsqueeze(0).to(self.device)
        state = torch.from_numpy(
            np.asarray(observation["joint_action"]["vector"], dtype=np.float32)
        ).reshape(1, 1, -1).to(self.device)
        task_ids = torch.tensor([self.task_id], dtype=torch.long, device=self.device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
            prediction = self.model(pixel_values, state, task_ids)
            actions = self.model.denormalize_action(prediction["action"])[0].cpu().numpy()
        self.queue.extend(actions[: self.horizon])


def get_model(usr_args):
    return RollPolicy(usr_args)


def eval(TASK_ENV, model, observation):
    # eval_policy.py 每次调用前都会重新 get_obs，这里每次只执行一步，队列空了才重新预测
    if not model.queue:
        model.plan(observation)
    TASK_ENV.take_action(model.queue.popleft().astype(np.float64), action_type="qpos")


def reset_model(model):
    model.queue.clear()
