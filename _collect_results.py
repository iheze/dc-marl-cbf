"""Collect experiment results and output a unified summary."""



import json, os

ROOT = "experiment_results"
ABL = "experiment_results_ablation"
METHODS = ["dcmarlcbf", "cbs", "maddpg", "mappo_lagrangian", "macpo", "gcbf_plus", "hmarl_cbf"]
ENVS = ["grid2d", "uav3d", "mujoco_safe", "warehouse"]
KEYS = ["collision_rate", "success_rate", "makespan", "sum_of_costs", "safety_margin_mean", "inference_time_ms"]

def load(env, method, root=ROOT):
    p = os.path.join(root, env, method, "aggregated.json")
    if not os.path.isfile(p):
        return None
    j = json.load(open(p))
    mr = j.get("main_results", {})
    return {k: (mr.get(k, {}).get("mean"), mr.get(k, {}).get("std")) for k in KEYS}, j.get("n_seeds")

for env in ENVS:
    print(f"\n{'='*78}\n{env}\n{'='*78}")
    for m in METHODS:
        r = load(env, m)
        if r is None:
            print(f"  {m:<18} MISSING aggregated.json")
            continue
        d, n = r
        cr = d["collision_rate"]; sr = d["success_rate"]; ms = d["makespan"]
        soc = d["sum_of_costs"]; sm = d["safety_margin_mean"]
        line = (f"  {m:<18} n={n}  sr={sr[0]:6.1f}+-{sr[1]:5.1f}%  col={cr[0]:.4f}+-{cr[1]:.4f}"
                f"  makespan={ms[0]:7.1f}  soc={soc[0]:10.1f}  margin={sm[0]:8.2f}")
        print(line)

print(f"\n{'='*78}\nAblation (CBF off)\n{'='*78}")
for env in ["grid2d", "uav3d"]:
    for m in ["dcmarlcbf"]:
        r = load(env, m, ABL)
        if r is None:
            print(f"  {env}/{m} MISSING")
            continue
        d, n = r
        print(f"  {env} n={n}  sr={d['success_rate'][0]:6.1f}+-{d['success_rate'][1]:5.1f}%  col={d['collision_rate'][0]:.4f}")
