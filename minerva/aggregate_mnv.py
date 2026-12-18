"""把 50 个单任务 LeRobot 数据集合并成一个 50 任务数据集，并核对帧数、任务表。用法：python aggregate_mnv.py <parts 目录> <输出目录>"""
import sys, json
from pathlib import Path
from lerobot.datasets.aggregate import aggregate_datasets
from lerobot.datasets.lerobot_dataset import LeRobotDataset

parts, out = Path(sys.argv[1]), Path(sys.argv[2])
tasks = sorted(p.name for p in parts.iterdir() if (p / ".DONE").exists())
assert len(tasks) == 50, len(tasks)
expected = sum(int((parts / t / ".DONE").read_text()) for t in tasks)
aggregate_datasets(repo_ids=[f"tp/{t}" for t in tasks], aggr_repo_id="tp/robotwin50_clean",
                   roots=[parts / t for t in tasks], aggr_root=out)
ds = LeRobotDataset("tp/robotwin50_clean", root=out)
print("episodes", ds.meta.total_episodes, "frames", ds.meta.total_frames, "expected", expected)
table = {str(name): int(row.task_index) for name, row in ds.meta.tasks.iterrows()}
print("tasks", len(table), json.dumps(table)[:300])
assert ds.meta.total_episodes == 2500 and ds.meta.total_frames == expected == 549787 and len(table) == 50
# 抽查：每个任务第一帧的 task_index 与任务表一致，图像形状正确
import numpy as np
for ep in (0, 777, 1500, 2499):
    idx = int(ds.meta.episodes[ep]["dataset_from_index"])
    item = ds[idx]
    print(ep, item["task"], int(item["task_index"]), tuple(item["observation.images.head_camera"].shape), tuple(item["action"].shape))
    assert table[item["task"]] == int(item["task_index"])
print("AGG_OK")
