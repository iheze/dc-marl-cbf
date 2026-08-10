"""统计显著性分析 + 论文 LaTeX 表格生成（可复现）。

主结果：experiment_results/{env}/{method}/aggregated.json（5 seeds，best 口径）
消融：experiment_results_ablation/{env}/dcmarlcbf/aggregated.json（CBF off，5 seeds）
配对数据：各 seed eval_log 的 checkpoint='best' 行。

注意：主表与消融均采用"同 seed 配对 t 检验"（与论文附录 Table 5 一致），
不使用独立样本 t 检验。与 _paired_stats.py 输出完全一致。

输出：
  experiment_results/analysis.txt   统计结果
  experiment_results/tables_latex.tex  LaTeX 表格
"""
import json
import math
import os

ROOT = "experiment_results"
ABL = "experiment_results_ablation"
MAIN_ENVS = ["grid2d", "uav3d"]
APPENDIX_ENVS = ["mujoco_safe", "warehouse"]
METHODS = ["dcmarlcbf", "cbs", "gcbf_plus", "hmarl_cbf", "macpo", "maddpg", "mappo_lagrangian"]
METHOD_LATEX = {
    "dcmarlcbf": "DC-MARL-CBF (ours)",
    "cbs": "CBS",
    "gcbf_plus": "GCBF+",
    "hmarl_cbf": "HMARL-CBF",
    "macpo": "MACPO",
    "maddpg": "MADDPG",
    "mappo_lagrangian": "MAPPO-Lagrangian",
}


def load_agg(env, method, root=ROOT):
    p = os.path.join(root, env, method, "aggregated.json")
    if not os.path.isfile(p):
        return None
    j = json.load(open(p))
    return j["main_results"]


def welch_t(x1, s1, n1, x2, s2, n2):
    """双样本 Welch t 检验，返回 (t, p, df)。"""
    se = math.sqrt(s1 * s1 / n1 + s2 * s2 / n2)
    if se == 0:
        return 0.0, 1.0, 0.0
    t = (x1 - x2) / se
    # Welch-Satterthwaite df
    a = s1 * s1 / n1
    b = s2 * s2 / n2
    df = (a + b) ** 2 / (a * a / (n1 - 1) + b * b / (n2 - 1)) if (a + b) > 0 else 0.0
    # 双侧 p（Student-t CDF 数值积分近似）
    p = _t_survival(t, df)
    return t, p, df


def _t_survival(t, df, steps=200000):
    """Student-t 双侧生存概率（2 * P(T > |t|)），数值积分。"""
    if df <= 0:
        return 1.0
    x = abs(t)
    if x > 100:
        return 0.0
    lo, hi = x, 60.0 if x < 60 else x + 20.0
    n = max(int((hi - lo) / 0.0002), 2000)
    dx = (hi - lo) / n
    # 被积函数：f(xi) = Gamma((df+1)/2)/(sqrt(df*pi)*Gamma(df/2)) * (1 + xi^2/df)^(-(df+1)/2)
    c = math.lgamma((df + 1) / 2) - math.lgamma(df / 2) - 0.5 * math.log(df * math.pi)
    s = 0.0
    for i in range(n):
        xi = lo + (i + 0.5) * dx
        s += math.exp(c - (df + 1) / 2 * math.log(1 + xi * xi / df))
    return 2.0 * s * dx


def paired_t(diffs):
    """配对 t 检验：diffs 为 on-off 差值列表。返回 (t, p)。"""
    n = len(diffs)
    if n < 2:
        return 0.0, 1.0
    mean = sum(diffs) / n
    var = sum((d - mean) ** 2 for d in diffs) / (n - 1)
    sd = math.sqrt(var)
    if sd == 0:
        t = float("inf")
    else:
        t = mean / (sd / math.sqrt(n))
    p = _t_survival(t, n - 1)
    return t, p


def load_best_per_seed(env, method, root=ROOT, n_seeds=5, metric="success_rate"):
    """返回各 seed 的 best checkpoint 重评指标列表。"""
    out = []
    for s in range(n_seeds):
        p = os.path.join(root, env, method, f"seed_{s}", "eval_log.jsonl")
        if not os.path.isfile(p):
            out.append(None)
            continue
        rows = [json.loads(l) for l in open(p)]
        best = [r for r in rows if r.get("checkpoint") == "best"]
        r = best[-1] if best else rows[-1]
        out.append(r[metric])
    return out


def fmt_p(p):
    if p < 0.001:
        return "<0.001"
    if p < 0.01:
        return "<0.01"
    if p < 0.05:
        return f"{p:.3f}"
    return f"{p:.3f}"


def main():
    lines = []
    def out(s=""):
        lines.append(s)

    out("=" * 70)
    out("DC-MARL-CBF 显著性分析（5 seeds, best checkpoint 口径）")
    out("=" * 70)

    # 1) 主结果表 + 配对 t 检验（同 seed 配对，与论文附录一致）
    for env in MAIN_ENVS:
        out("")
        out(f"--- {env} ---")
        out(f"{'method':<22}{'sr%±std':<18}{'col±std':<18}{'t vs ours':<12}{'p':<10}")
        for m in METHODS:
            j = load_agg(env, m)
            if j is None:
                out(f"{METHOD_LATEX[m]:<22}  (missing)")
                continue
            sr, cr = j["success_rate"], j["collision_rate"]
            if m != "dcmarlcbf":
                ours = load_best_per_seed(env, "dcmarlcbf", ROOT, 5, "success_rate")
                bl = load_best_per_seed(env, m, ROOT, 5, "success_rate")
                diffs = [a - b for a, b in zip(ours, bl) if a is not None and b is not None]
                t, p = paired_t(diffs)
                out(f"{METHOD_LATEX[m]:<22}{sr['mean']:>6.1f}±{sr['std']:<4.1f}  "
                    f"{cr['mean']:>5.3f}±{cr['std']:<5.3f}  {t:>8.2f}  {fmt_p(p):<8}")
            else:
                out(f"{METHOD_LATEX[m]:<22}{sr['mean']:>6.1f}±{sr['std']:<4.1f}  "
                    f"{cr['mean']:>5.3f}±{cr['std']:<5.3f}  (baseline)")

    # 2) 消融配对 t 检验
    out("")
    out("=" * 70)
    out("消融（CBF on vs off）配对 t 检验（同 seed 配对）")
    out("=" * 70)
    for env in MAIN_ENVS:
        on = load_best_per_seed(env, "dcmarlcbf", ROOT, 5)
        off = load_best_per_seed(env, "dcmarlcbf", ABL, 5)
        pairs = [(a, b) for a, b in zip(on, off) if a is not None and b is not None]
        diffs = [a - b for a, b in pairs]
        t, p = paired_t(diffs)
        out(f"{env}: on={on} off={off}")
        out(f"  per-seed diff={[f'{d:+.1f}' for d in diffs]} -> mean={sum(diffs)/len(diffs):+.1f}pp")
        out(f"  paired t={t:.3f}, p={fmt_p(p)}")
        # 独立检验（非配对）
        on_agg = load_agg(env, "dcmarlcbf", ROOT)
        off_agg = load_agg(env, "dcmarlcbf", ABL)
        if on_agg and off_agg:
            t2, p2, df2 = welch_t(on_agg["success_rate"]["mean"], on_agg["success_rate"]["std"], 5,
                                  off_agg["success_rate"]["mean"], off_agg["success_rate"]["std"], 5)
            out(f"  independent t={t2:.3f}, p={fmt_p(p2)} (Welch)")

    # 3) LaTeX 表
    out("")
    out("=" * 70)
    out("LaTeX 表格（主结果）")
    out("=" * 70)
    for env in MAIN_ENVS + APPENDIX_ENVS:
        out(f"% --- {env} ---")
        out(r"\begin{table}[t]")
        out(r"\centering")
        out(r"\caption{Success rate (\%) and collision rate on " + env.replace("_", "\\_") + r".}")
        out(r"\label{tab:" + env.replace("_", "") + r"}")
        out(r"\begin{tabular}{lcc}")
        out(r"\toprule")
        out(r"Method & Success rate (\%) & Collision rate \\")
        out(r"\midrule")
        # 先收集全部方法数据，判断 ours 是否列最优（仅对最优列加粗）
        rows = {}
        for m in METHODS:
            j = load_agg(env, m)
            if j is None:
                rows[m] = None
                continue
            rows[m] = (j["success_rate"]["mean"], j["success_rate"]["std"],
                       j["collision_rate"]["mean"], j["collision_rate"]["std"])
        valid = {m: v for m, v in rows.items() if v is not None}
        ours_v = rows.get("dcmarlcbf")
        best_sr = max((v[0] for v in valid.values()), default=None)
        best_cr = min((v[2] for v in valid.values()), default=None)
        # 只有 dcmarlcbf 成功率为列最优且 >0 时才加粗成功率；碰撞率为列最优时才加粗
        bold_sr = ours_v is not None and best_sr is not None \
            and ours_v[0] == best_sr and ours_v[0] > 0
        bold_cr = ours_v is not None and best_cr is not None and ours_v[2] == best_cr
        for m in METHODS:
            v = rows.get(m)
            if v is None:
                if m == "cbs" and env == "warehouse":
                    out(METHOD_LATEX[m] + r" & N/A & N/A \\")
                else:
                    out(METHOD_LATEX[m] + " & -- & -- \\\\")
                continue
            sr_mean, sr_std, cr_mean, cr_std = v
            if m != "dcmarlcbf":
                b1, b2 = ("", ""), ("", "")
            else:
                b1 = (r"\textbf{", r"}") if bold_sr else ("", "")
                b2 = (r"\textbf{", r"}") if bold_cr else ("", "")
            out(f"{METHOD_LATEX[m]} & {b1[0]}{sr_mean:.1f} $\\pm$ {sr_std:.1f}{b1[1]} "
                f"& {b2[0]}{cr_mean:.3f} $\\pm$ {cr_std:.3f}{b2[1]} \\\\")
        out(r"\bottomrule")
        out(r"\end{tabular}")
        if env == "warehouse":
            out(r"\begin{tablenotes}[flushleft,small]")
            out(r"\item N/A: CBS is not scalable to warehouse (n=50 agents). ")
            out(r"\end{tablenotes}")
        out(r"\end{table}")
        out("")

    # 4) LaTeX 消融表
    out(r"% --- ablation ---")
    out(r"\begin{table}[t]")
    out(r"\centering")
    out(r"\caption{Ablation: CBF on vs off (5 seeds).}")
    out(r"\label{tab:ablation}")
    out(r"\begin{tabular}{lcc}")
    out(r"\toprule")
    out(r"Environment & CBF on & CBF off \\")
    out(r"\midrule")
    for env in MAIN_ENVS:
        on_agg = load_agg(env, "dcmarlcbf", ROOT)
        off_agg = load_agg(env, "dcmarlcbf", ABL)
        out(f"{env} & {on_agg['success_rate']['mean']:.1f} $\\pm$ {on_agg['success_rate']['std']:.1f} "
            f"& {off_agg['success_rate']['mean']:.1f} $\\pm$ {off_agg['success_rate']['std']:.1f} \\\\")
    out(r"\bottomrule")
    out(r"\end{tabular}")
    out(r"\end{table}")

    text = "\n".join(lines)
    with open(os.path.join(ROOT, "analysis.txt"), "w", encoding="utf-8") as f:
        f.write(text)
    with open(os.path.join(ROOT, "tables_latex.tex"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
    print("saved analysis.txt + tables_latex.tex")


if __name__ == "__main__":
    main()
