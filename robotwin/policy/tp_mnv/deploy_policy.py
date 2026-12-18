"""MINERVA 在 RoboTwin 官方评测脚本 script/eval_policy.py 下的策略接口。
RoboTwin 仿真跑在 Python 3.10 环境，MINERVA 需要 Python 3.12，所以这里只起一个策略服务子进程（mnv_server.py），
每步把三路相机原图（uint8 RGB，240×320）和 14 维关节向量发过去，拿回一个 14 维绝对关节目标。
图像缩放、裁剪、归一化全部由 MINERVA 检查点自带的处理器做，这里不做任何图像处理。
"""
import os
import subprocess
import tempfile
import time
from multiprocessing.connection import Client

import numpy as np

MNV_PYTHON = os.environ["TP_MNV_PYTHON"]  # MINERVA 环境里的 python（Python 3.12）
SERVER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mnv_server.py")


class MnvPolicy:
    def __init__(self, usr_args):
        self.sock = os.path.join(tempfile.mkdtemp(prefix="tpmnv_"), "s")
        env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "VIRTUAL_ENV", "LD_LIBRARY"))}
        env["PYTHONUNBUFFERED"] = "1"
        self.proc = subprocess.Popen([MNV_PYTHON, SERVER, usr_args["mnv_ckpt"], self.sock, usr_args["task_name"]], env=env)
        deadline = time.time() + 600
        while not os.path.exists(self.sock):
            if self.proc.poll() is not None:
                raise RuntimeError(f"mnv_server exited with {self.proc.returncode}")
            if time.time() > deadline:
                raise TimeoutError("mnv_server did not start")
            time.sleep(0.5)
        self.conn = Client(self.sock, family="AF_UNIX")
        self.cams = [c.split(".")[-1] for c in self.conn.recv()["cams"]]

    def reset(self):
        self.conn.send({"cmd": "reset"})
        self.conn.recv()

    def act(self, observation):
        images = {}
        for cam in self.cams:
            rgb = observation["observation"][cam]["rgb"]
            assert rgb.dtype == np.uint8 and rgb.shape == (240, 320, 3), (cam, rgb.dtype, rgb.shape)
            images[cam] = np.ascontiguousarray(rgb).tobytes()
        state = np.asarray(observation["joint_action"]["vector"], dtype=np.float32)
        assert state.shape == (14,)
        self.conn.send({"cmd": "act", "images": images, "hw": (240, 320), "state": state.tolist()})
        return np.asarray(self.conn.recv()["action"], dtype=np.float64)

    def __del__(self):
        try:
            self.conn.send({"cmd": "close"})
            self.proc.wait(timeout=10)
        except Exception:
            pass


def get_model(usr_args):
    return MnvPolicy(usr_args)


def eval(TASK_ENV, model, observation):
    # 时间集成协议：每步都重新规划，一次只执行一个动作
    TASK_ENV.take_action(model.act(observation), action_type="qpos")


def reset_model(model):
    model.reset()
