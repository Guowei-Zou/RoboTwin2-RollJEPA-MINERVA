"""把 RoboTwin 2.0 官方示范（单任务 50 条）转成 LeRobot v3.0 数据集，任务字符串 = 任务名（给任务编号策略用）。
约定同 RoboTwin 官方 ACT 处理脚本：观测取第 t 帧图像和关节向量，动作取第 t+1 帧关节向量，每条示范 T-1 步。
官方 HDF5 的 JPEG 解码后直接就是 RGB（存的时候没做通道交换），这里不再交换。
用法：python build_mnv_dataset.py <任务名> <输出根目录>
"""
import sys, shutil
from pathlib import Path
import cv2, h5py, numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

import os
SRC = Path(os.environ["ROBOTWIN_DATA"])  # RoboTwin 2.0 示范解压后的目录
CAMS = ("head_camera", "left_camera", "right_camera")
task, out_root = sys.argv[1], Path(sys.argv[2])
root = out_root / task
if (root / ".DONE").exists():
    sys.exit(0)
import os
try:
    os.mkdir(out_root / f".lock_{task}")  # 原子锁：同一任务只让一个进程转
except FileExistsError:
    sys.exit(0)
if root.exists():
    shutil.rmtree(root)
features = {f"observation.images.{c}": {"dtype": "video", "shape": (240, 320, 3),
                                        "names": ["height", "width", "channels"]} for c in CAMS}
features["observation.state"] = {"dtype": "float32", "shape": (14,), "names": None}
features["action"] = {"dtype": "float32", "shape": (14,), "names": None}
ds = LeRobotDataset.create(repo_id=f"tp/{task}", fps=25, features=features, root=root,
                           robot_type="aloha-agilex", use_videos=True, image_writer_threads=6)
frames = 0
for ep in range(50):
    with h5py.File(SRC / task / "aloha-agilex_clean_50" / "data" / f"episode{ep}.hdf5", "r") as f:
        vec = f["joint_action/vector"][()].astype(np.float32)
        rgb = {c: f[f"observation/{c}/rgb"][()] for c in CAMS}
    for t in range(len(vec) - 1):
        frame = {"observation.state": vec[t], "action": vec[t + 1], "task": task}
        for c in CAMS:
            img = cv2.imdecode(np.frombuffer(rgb[c][t], np.uint8), cv2.IMREAD_COLOR)
            assert img.shape == (240, 320, 3), img.shape
            frame[f"observation.images.{c}"] = img
        ds.add_frame(frame)
        frames += 1
    ds.save_episode()
ds.finalize()
(root / ".DONE").write_text(str(frames))
print(task, "episodes 50 frames", frames)
