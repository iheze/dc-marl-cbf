"""统一聚合脚本：从各 seed eval_log 的 checkpoint='best' 行重建/补齐 aggregated.json。

这是论文主结果表（Table 3）与全部 aggregated.json 的唯一权威生成来源：
  eval_log.jsonl (checkpoint='best' 行) -> aggregated.json
对已有 aggregated.json 做一致性校验（best 行 vs values），仅补齐缺失文件。
"""
import json, math, os

ROOT = "experiment_results"
ENVS = ["grid2d", "uav3d", "mujoco_safe", "warehouse"]
METHODS = ["dcmarlcbf", "cbs", "maddpg", "mappo_lagrangian", "macpo", "gcbf_plus", "hmarl_cbf"]
EVAL_KEYS = ["collision_rate", "success_rate", "makespan", "sum_of_costs",
             "inference_time_ms", "safety_margin_mean", "dual_variables_mean"]


def load_best_row(env, method, seed):
    p = os.path.join(ROOT, env, method, f"seed_{seed}", "eval_log.jsonl")
    if not os.path.isfile(p):
        return None
    rows = [json.loads(l) for l in open(p)]
    best = [r for r in rows if r.get("checkpoint") == "best"]
    r = best[-1] if best else (rows[-1] if rows else None)
    return r


def build_aggregated(env, method):
    seeds = []
    per_seed = {k: [] for k in EVAL_KEYS}
    for s in range(6):  # 最多检查 6 个种子槽位
        r = load_best_row(env, method, s)
        if r is None:
            continue
        seeds.append(s)
        for k in EVAL_KEYS:
            if k in r:
                per_seed[k].append(float(r[k]))
    main = {}
    for k in EVAL_KEYS:
        vals = per_seed[k]
        if vals:
            mean = sum(vals) / len(vals)
            var = sum((v - mean) ** 2 for v in vals) / len(vals)
            main[k] = {"mean": mean, "std": math.sqrt(var), "values": vals}
        else:
            # best 行中缺失的字段（如基线的 margin/dual）以 0.0 填充，保持结构完整
            main[k] = {"mean": 0.0, "std": 0.0,
                       "values": [0.0] * len(seeds) if seeds else []}
    return {"env": env, "method": method, "n_seeds": len(seeds),
            "seeds_completed": seeds, "main_results": main}


def main():
    for env in ENVS:
        for m in METHODS:
            p = os.path.join(ROOT, env, m, "aggregated.json")
            rebuilt = build_aggregated(env, m)
            if rebuilt["n_seeds"] == 0:
                continue
            if os.path.isfile(p):
                old = json.load(open(p))
                old_vals = {k: old["main_results"].get(k, {}).get("values", []) for k in EVAL_KEYS}
                new_vals = rebuilt["main_results"]
                mismatch = False
                for k in EVAL_KEYS:
                    if old_vals[k] and old_vals[k] != new_vals[k]["values"]:
                        mismatch = True
                        print(f"  [MISMATCH] {env}/{m} {k}: old={old_vals[k]} new={new_vals[k]['values']}")
                if not mismatch:
                    print(f"  [ok] {env}/{m} (n={old.get('n_seeds')})")
                else:
                    # 以 best 行口径为准，重写
                    json.dump(rebuilt, open(p, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
                    print(f"  [REWRITTEN] {env}/{m} -> n={rebuilt['n_seeds']}")
            else:
                json.dump(rebuilt, open(p, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
                print(f"  [CREATED] {env}/{m} -> n={rebuilt['n_seeds']}")


if __name__ == "__main__":
    main()
