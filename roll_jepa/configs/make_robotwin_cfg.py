"""由 Roll-JEPA 官方 LIBERO 配置（第 30 轮解冻 ResNet-18 那一档）生成 RoboTwin 配置，只改数据相关项。"""
import sys
from pathlib import Path
from omegaconf import OmegaConf
P = Path(sys.argv[1])  # 项目根目录
import os
root = os.environ["ROBOTWIN_DATA"]  # RoboTwin 2.0 示范解压后的目录：<任务>/aloha-agilex_clean_50/data/episode*.hdf5
tasks = sorted(p.name for p in Path(root).iterdir() if (p / "aloha-agilex_clean_50" / "data" / "episode49.hdf5").is_file())
assert len(tasks) == 50, len(tasks)
here = Path(__file__).resolve().parent
C3 = ["head_camera", "left_camera", "right_camera"]
for name, cams, workers, base in (("head", ["head_camera"], 16, "libero_unfreeze30_roll_jepa.yaml"), ("cam3", C3, 28, "libero_unfreeze30_roll_jepa.yaml"), ("cam3_u20", C3, 28, "libero_unfreeze20_lr5e-5_roll_jepa.yaml")):
    cfg = OmegaConf.load(here / base)
    cfg.common.action_dim = 14
    cfg.common.state_dim = 14
    cfg.dataset = OmegaConf.create({
        "type": "robotwin", "task_suites": ["robotwin2_clean50"], "root": root, "task_names": tasks, "setting": "aloha-agilex_clean_50",
        "episodes_per_task": 50, "camera_names": cams, "image_size": [224, 224],
        "norm_stats_path": str(P / "data" / "robotwin_stats_joint14.json"),
        "index_cache": str(P / "data" / "robotwin_index.json"),
    })
    cfg.system.num_workers = workers
    cfg.system.prefetch_factor = 4
    OmegaConf.save(cfg, here / f"robotwin_{name}.yaml")
    print(name, len(tasks), cams)
