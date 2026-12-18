"""统计 RoboTwin 示范的动作、关节状态最小最大值，写成 Roll-JEPA 的归一化文件格式（顶层键沿用 libero）。"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import h5py, numpy as np
from omegaconf import OmegaConf
from dataloader.robotwin_dataset import create_robotwin_dataset

config = OmegaConf.load(sys.argv[1])
dataset = create_robotwin_dataset(config)
alo = np.full(14, np.inf); ahi = np.full(14, -np.inf); slo = alo.copy(); shi = ahi.copy(); frames = 0
for path, _, length in dataset.episodes:
    with h5py.File(path, "r") as f:
        v = f["joint_action/vector"][()]
    assert np.isfinite(v).all(), path
    a, s = v[1:], v[:-1]  # 动作 = 第 t+1 帧关节向量；状态 = 第 t 帧关节向量（Codex 12-15 建议分别统计）
    alo = np.minimum(alo, a.min(0)); ahi = np.maximum(ahi, a.max(0))
    slo = np.minimum(slo, s.min(0)); shi = np.maximum(shi, s.max(0)); frames += length
out = {"libero": {"meta": {"episodes": len(dataset.episodes), "frames": frames, "tasks": len(dataset.task_names)},
                  "action": {"min": alo.tolist(), "max": ahi.tolist()},
                  "proprio": {"min": slo.tolist(), "max": shi.tolist()}}}
Path(config.dataset.norm_stats_path).write_text(json.dumps(out, indent=1))
print(json.dumps(out["libero"]["meta"]))
print("action range", np.round(ahi - alo, 3).tolist())
print("state  range", np.round(shi - slo, 3).tolist())
print("动作与状态极值最大差", float(max(np.abs(alo - slo).max(), np.abs(ahi - shi).max())))
