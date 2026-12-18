"""RoboTwin 2.0 官方示范（aloha-agilex，关节空间）的数据集，接口与 LiberoJointJEPAProprioDataset 一致。

约定参照 RoboTwin 官方 policy/ACT/process_data.py（官方脚本最后一步会重复用倒数第二帧的状态当动作，这里用真正的下一帧，Codex 12-15 核对过）：第 t 步观测 = 第 t 帧图像 + joint_action/vector[t]，
第 t 步动作 = joint_action/vector[t+1]（下一帧的绝对关节目标），每条示范可用步数 = 帧数 - 1。
官方 HDF5 里的 JPEG 是直接对 RGB 数组 cv2.imencode 得到的，所以 cv2.imdecode 的结果本身就是 RGB，不做通道交换。
"""
import json
import os
from collections import OrderedDict
from pathlib import Path

import cv2
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from utils.image_preprocess_roll_jepa import resize_rgb

cv2.setNumThreads(1)  # 每个数据进程只用 1 个解码线程，避免几十个进程互相抢核（不改变结果）


def decode_robotwin_rgb(buffer):
    image = cv2.imdecode(np.frombuffer(buffer, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("JPEG decoding failed")
    return image  # 已是 RGB，见文件头说明


class RoboTwinJEPADataset(Dataset):
    def __init__(self, root, task_names, camera_names, setting="aloha-agilex_clean_50",
                 episodes_per_task=50, image_size=(224, 224), action_chunk_size=16,
                 hdf5_cache_size=8, use_proprio=True, index_cache=None):
        self.root = Path(root)
        self.task_names = list(task_names)
        self.task_to_id = {name: i for i, name in enumerate(self.task_names)}
        self.camera_names = tuple(camera_names)
        self.image_size = tuple(image_size)
        self.action_chunk_size = action_chunk_size
        self.hdf5_cache_size = hdf5_cache_size
        self.use_proprio = use_proprio
        self.file_cache = OrderedDict()
        index = None
        if index_cache and Path(index_cache).is_file():
            index = json.loads(Path(index_cache).read_text())
        if index is None:
            index = []
            for task in self.task_names:
                for episode in range(episodes_per_task):
                    path = self.root / task / setting / "data" / f"episode{episode}.hdf5"
                    with h5py.File(path, "r") as file:
                        frames = int(file["joint_action/vector"].shape[0])
                    index.append([str(path), task, frames])
            if index_cache:
                Path(index_cache).write_text(json.dumps(index))
        local_root = os.environ.get("TP_ROBOTWIN_ROOT")  # 同一份数据拷到节点本地内存盘后的位置（只为读得快）
        if local_root:
            index = [[path.replace(str(self.root), local_root, 1), task, frames] for path, task, frames in index]
        self.episodes = [
            (path, self.task_to_id[task], frames - 1) for path, task, frames in index if frames >= 3
        ]
        expected = len(self.task_names) * episodes_per_task
        if len(self.episodes) != expected:
            raise ValueError(f"Expected {expected} episodes, found {len(self.episodes)}")
        lengths = np.array([episode[2] for episode in self.episodes], dtype=np.int64)
        self.episode_ends = np.cumsum(lengths)
        self.episode_starts = self.episode_ends - lengths

    def __len__(self):
        return int(self.episode_ends[-1])

    def _get_file(self, path):
        if path in self.file_cache:
            self.file_cache.move_to_end(path)
            return self.file_cache[path]
        file = h5py.File(path, "r")
        self.file_cache[path] = file
        if len(self.file_cache) > self.hdf5_cache_size:
            _, oldest = self.file_cache.popitem(last=False)
            oldest.close()
        return file

    def close(self):
        for file in self.file_cache.values():
            file.close()
        self.file_cache.clear()

    def _images(self, file, frame):
        return np.stack([
            np.ascontiguousarray(resize_rgb(
                decode_robotwin_rgb(file["observation"][camera]["rgb"][frame]), self.image_size
            ).transpose(2, 0, 1))
            for camera in self.camera_names
        ])

    def _actions(self, vector, anchor, length):
        indices = np.arange(anchor, anchor + self.action_chunk_size)
        mask = indices < length
        indices = np.clip(indices, 0, length - 1) + 1  # 动作 = 下一帧关节目标
        low, high = int(indices[0]), int(indices[-1]) + 1
        actions = vector[low:high][indices - low].astype(np.float32)
        actions *= mask[:, None].astype(np.float32)
        return actions, mask

    def __getitem__(self, index):
        episode_index = int(np.searchsorted(self.episode_ends, index, side="right"))
        anchor = index - int(self.episode_starts[episode_index])
        path, task_id, length = self.episodes[episode_index]
        file = self._get_file(path)
        vector = file["joint_action/vector"]
        actions, action_mask = self._actions(vector, anchor, length)
        next_actions, next_mask = self._actions(vector, anchor + self.action_chunk_size, length)
        future_anchor = min(anchor + self.action_chunk_size, length - 1)
        sample = {
            "pixel_values": torch.from_numpy(self._images(file, anchor)),
            "future_pixel_values": torch.from_numpy(self._images(file, future_anchor)),
            "future_observation_mask": torch.tensor(
                anchor + self.action_chunk_size < length, dtype=torch.bool
            ),
            "action_sequence": torch.from_numpy(actions),
            "action_mask": torch.from_numpy(action_mask),
            "next_action_sequence": torch.from_numpy(next_actions),
            "next_action_mask": torch.from_numpy(next_mask),
            "task_id": torch.tensor(task_id, dtype=torch.long),
        }
        if self.use_proprio:
            sample["state"] = torch.from_numpy(vector[anchor].astype(np.float32)).unsqueeze(0)
            sample["future_state"] = torch.from_numpy(
                vector[future_anchor].astype(np.float32)
            ).unsqueeze(0)
        return sample


def create_robotwin_dataset(config):
    dataset_config = config.dataset
    return RoboTwinJEPADataset(
        root=dataset_config.root,
        task_names=list(dataset_config.task_names),
        camera_names=list(dataset_config.camera_names),
        setting=dataset_config.get("setting", "aloha-agilex_clean_50"),
        episodes_per_task=dataset_config.get("episodes_per_task", 50),
        image_size=tuple(dataset_config.image_size),
        action_chunk_size=config.common.action_chunk_size,
        hdf5_cache_size=config.system.get("hdf5_cache_size", 8),
        use_proprio=config.model.use_proprio,
        index_cache=dataset_config.get("index_cache"),
    )
