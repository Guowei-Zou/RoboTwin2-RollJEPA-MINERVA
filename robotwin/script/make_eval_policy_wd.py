# 从 eval_policy_n.py 生成 eval_policy_wd.py：只加「状态文件 + 续跑 + 跳过坏种子」，评测逻辑不动
import sys
P = sys.argv[1].rstrip("/") + "/script/"  # 用法：python make_eval_policy_wd.py <RoboTwin 根目录>（先打 eval_policy_n.patch）
s = open(P + "eval_policy_n.py", encoding="utf-8").read()
def rep(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old)
    s = s.replace(old, new)
rep("""    now_seed = st_seed
    task_total_reward = 0
""", """    now_seed = st_seed
    task_total_reward = 0

    # ---- tp_1215 看门狗续跑（12-17 加）：TP_WD_STATE 指向状态文件。外部看门狗发现日志和状态文件长时间不动就杀掉进程重启；
    # 重启后从状态文件接着评，上次正在评（已过专家筛选、渲染时卡死或崩溃）的那个种子记为坏种子并跳过。不设 TP_WD_STATE 时行为与原脚本相同。
    import json as _json
    _wd_path = os.environ.get("TP_WD_STATE")
    _wd = {"skipped": [], "pending_seed": None}

    def _wd_save(**kw):
        if not _wd_path:
            return
        _wd.update(kw)
        with open(_wd_path + ".tmp", "w") as _f:
            _json.dump(_wd, _f)
        os.replace(_wd_path + ".tmp", _wd_path)

    if _wd_path and os.path.exists(_wd_path):
        with open(_wd_path) as _f:
            _wd.update(_json.load(_f))
        TASK_ENV.suc = _wd.get("suc", 0)
        TASK_ENV.test_num = _wd.get("test_num", 0)
        now_id = _wd.get("now_id", 0)
        succ_seed = _wd.get("succ_seed", 0)
        suc_test_seed_list = list(_wd.get("seed_list", []))
        now_seed = _wd.get("now_seed", st_seed)
        if _wd.get("pending_seed") is not None:
            _bad = _wd["pending_seed"]
            _wd["skipped"].append(_bad)
            now_seed = _bad + 1
            print(f"[tp_wd] 跳过种子 {_bad}：上次评到这个种子时渲染超时或崩溃", flush=True)
        _wd_save(pending_seed=None, now_seed=now_seed)
        print(f"[tp_wd] 续跑：已完成 {TASK_ENV.test_num} 回合，成功 {TASK_ENV.suc}，从种子 {now_seed} 继续，已跳过 {_wd['skipped']}", flush=True)
    # ---- tp_1215 看门狗续跑 结束
""")
rep("""    while succ_seed < test_num:
        render_freq = args["render_freq"]
""", """    while succ_seed < test_num:
        _wd_save(suc=TASK_ENV.suc, test_num=TASK_ENV.test_num, now_id=now_id, succ_seed=succ_seed,
                 seed_list=list(suc_test_seed_list), now_seed=now_seed, pending_seed=None)  # tp_1215：回合边界存状态，兼作心跳
        render_freq = args["render_freq"]
""")
rep("""        TASK_ENV.setup_demo(now_ep_num=now_id, seed=now_seed, is_test=True, **args)
        episode_info_list = [episode_info["info"]]
""", """        _wd_save(pending_seed=now_seed)  # tp_1215：记下正在评的种子
        TASK_ENV.setup_demo(now_ep_num=now_id, seed=now_seed, is_test=True, **args)
        episode_info_list = [episode_info["info"]]
""")
rep("""    return now_seed, TASK_ENV.suc
""", """    _wd_save(suc=TASK_ENV.suc, test_num=TASK_ENV.test_num, now_id=now_id, succ_seed=succ_seed,
             seed_list=list(suc_test_seed_list), now_seed=now_seed, pending_seed=None, done=True)
    if _wd["skipped"]:
        print(f"[tp_wd] 本任务跳过的种子：{_wd['skipped']}", flush=True)
    return now_seed, TASK_ENV.suc
""")
open(P + "eval_policy_wd.py", "w", encoding="utf-8").write(s)
print("PATCH_OK")
