"""生成真实配对 t 检验统计（dcmarlcbf vs 各基线，同 seed 配对）。

基于各 seed eval_log 的 checkpoint='best' 行，success_rate / collision_rate。
输出：
  experiment_results/stats_paired.txt   LaTeX 表格文本
  experiment_results/paired_t_stats.json 结构化统计（逐种子数据 + t/p/Δ）

这是论文附录 Table 5 的唯一权威统计来源。
"""
import json, math, os

ROOT = "experiment_results"
# (环境, 该环境种子数)：grid2d/uav3d 为 5 seeds，warehouse 为 3 seeds
ENVS = [("grid2d", 5), ("uav3d", 5), ("warehouse", 3)]
METHODS = ["dcmarlcbf", "cbs", "maddpg", "mappo_lagrangian", "macpo", "gcbf_plus", "hmarl_cbf"]


def load_best(env, method, seed):
    p = os.path.join(ROOT, env, method, f"seed_{seed}", "eval_log.jsonl")
    if not os.path.isfile(p):
        return None
    rows = [json.loads(l) for l in open(p)]
    best = [r for r in rows if r.get("checkpoint") == "best"]
    if best:
        return best[-1]
    return rows[-1] if rows else None


def t_survival(t, df, steps=200000):
    if df <= 0:
        return 1.0
    x = abs(t)
    if x > 100:
        return 0.0
    lo, hi = x, 60.0 if x < 60 else x + 20.0
    n = max(int((hi - lo) / 0.0002), 2000)
    dx = (hi - lo) / n
    c = math.lgamma((df + 1) / 2) - math.lgamma(df / 2) - 0.5 * math.log(df * math.pi)
    s = 0.0
    for i in range(n):
        xi = lo + (i + 0.5) * dx
        s += math.exp(c - (df + 1) / 2 * math.log(1 + xi * xi / df))
    return 2.0 * s * dx


def paired(diffs):
    n = len(diffs)
    if n < 2:
        return 0.0, 1.0
    mean = sum(diffs) / n
    var = sum((d - mean) ** 2 for d in diffs) / (n - 1)
    sd = math.sqrt(var)
    if sd == 0:
        if mean == 0:
            return 0.0, 1.0  # 两方法逐种子完全相同，无差异
        return (float("inf") if mean > 0 else float("-inf")), 0.0
    t = mean / (sd / math.sqrt(n))
    return t, t_survival(t, n - 1)


def fmt_p(p):
    if p < 0.001:
        return r"$p<0.001$"
    if p < 0.01:
        return r"$p<0.01$"
    if p < 0.05:
        return r"$p=%.3f$" % p
    return r"$p=%.3f$" % p


def main():
    out = []
    stats_json = {}
    for env, n_seeds in ENVS:
        out.append(f"% ===== {env} ===== (paired t, {n_seeds} seeds, best checkpoint)")
        stats_json[env] = {}
        for metric in ["success_rate", "collision_rate"]:
            ours = [load_best(env, "dcmarlcbf", s) for s in range(n_seeds)]
            rows = []
            metric_out = {}
            for m in METHODS[1:]:
                bl = [load_best(env, m, s) for s in range(n_seeds)]
                pairs = [(ours[s], bl[s]) for s in range(n_seeds)
                         if ours[s] is not None and bl[s] is not None]
                if len(pairs) < 2:
                    rows.append((m, None))
                    metric_out[m] = {"n_pairs": len(pairs), "insufficient": True}
                    continue
                diffs = [o[metric] - b[metric] for o, b in pairs]
                t, p = paired(diffs)
                rows.append((m, (t, p, sum(diffs) / len(diffs))))
                # 逐种子原始值与差异（供补充材料）
                metric_out[m] = {
                    "n_pairs": len(pairs),
                    "ours_per_seed": [round(o[metric], 4) for o, _ in pairs],
                    "baseline_per_seed": [round(b[metric], 4) for _, b in pairs],
                    "per_seed_diff": [round(d, 4) for d in diffs],
                    "mean_diff": round(sum(diffs) / len(diffs), 4),
                    "t_stat": round(t, 3),
                    "p_value": round(p, 4),
                }
            out.append(f"  metric={metric}")
            for m, r in rows:
                if r is None:
                    out.append(f"    {m:<18}  insufficient data")
                    continue
                t, p, md = r
                out.append(f"    {m:<18}  diff={md:+.2f}  t={t:7.2f}  p={fmt_p(p)}")
            stats_json[env][metric] = metric_out

    text = "\n".join(out)
    with open(os.path.join(ROOT, "stats_paired.txt"), "w", encoding="utf-8") as f:
        f.write(text)
    with open(os.path.join(ROOT, "paired_t_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats_json, f, indent=2, ensure_ascii=False)
    print(text)
    print("\n== saved: stats_paired.txt + paired_t_stats.json ==")


if __name__ == "__main__":
    main()
