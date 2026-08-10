"""Dump per-seed best-checkpoint success_rate / collision_rate (authoritative source).
Writes experiment_results/per_seed_data.json (single source for the supplementary).
"""
import json, os

ROOT = "experiment_results"
ENVS = ["grid2d", "uav3d", "warehouse"]
METHODS = ["dcmarlcbf", "cbs", "gcbf_plus", "hmarl_cbf", "macpo", "maddpg", "mappo_lagrangian"]
MAX_SEEDS = 6

def n_completed_seeds(env, method):
    for s in range(MAX_SEEDS):
        if not os.path.isfile(os.path.join(ROOT, env, method, f"seed_{s}", "eval_log.jsonl")):
            return s
    return MAX_SEEDS

def load_best(env, method, seed):
    p = os.path.join(ROOT, env, method, f"seed_{seed}", "eval_log.jsonl")
    if not os.path.isfile(p):
        return None
    rows = [json.loads(l) for l in open(p)]
    best = [r for r in rows if r.get("checkpoint") == "best"]
    r = best[-1] if best else (rows[-1] if rows else None)
    if r is None:
        return None
    return {"success_rate": r.get("success_rate"), "collision_rate": r.get("collision_rate")}

out = {}
for env in ENVS:
    out[env] = {}
    for m in METHODS:
        n = n_completed_seeds(env, m)
        out[env][m] = {"n_seeds": n, "seeds": {f"seed_{s}": load_best(env, m, s) for s in range(n)}}
json.dump(out, open(os.path.join(ROOT, "per_seed_data.json"), "w", encoding="utf-8"),
          indent=2, ensure_ascii=False)

# also print a compact table
for env in ENVS:
    n_all = max((out[env][m]["n_seeds"] for m in METHODS), default=0)
    print(f"\n=== {env} ===")
    print(f"{'method':<18}" + "".join(f"{'seed'+str(s):>10}" for s in range(n_all)))
    for m in METHODS:
        row = out[env][m]["seeds"]
        vals = []
        for s in range(out[env][m]["n_seeds"]):
            r = row[f"seed_{s}"]
            vals.append(f"{r['success_rate']:>6.1f}" if r else "   --")
        print(f"{m:<18}" + "".join(f"{v:>10}" for v in vals))
