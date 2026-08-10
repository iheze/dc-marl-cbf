"""绘制训练曲线图：success_rate / collision_rate vs iteration（多 seeds mean ± std band）。

输入：experiment_results/{env}/{method}/seed_{i}/eval_log.jsonl
输出：
  experiment_results/figures/{env}_{metric}.png     （单环境单指标，默认）
  figures/training_curves.pdf/.png                  （附录 2x3 组合网格图，期刊用矢量 PDF）

用法：
    python _plot_curves.py                          # 默认 4 env
    python _plot_curves.py --env grid2d uav3d       # 指定 env
"""
import argparse
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# --- Unified Nature-style rcParams (consistent with _regenerate_paper_figures.py) ---
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "svg.fonttype": "none",          # editable text in SVG
    "pdf.fonttype": 42,              # editable TrueType text in PDF
    "font.size": 7,
    "axes.titlesize": 7,
    "axes.labelsize": 7,
    "xtick.labelsize": 6,
    "ytick.labelsize": 6,
    "legend.fontsize": 5.8,
    "axes.linewidth": 0.6,
    "lines.linewidth": 0.9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "figure.dpi": 300,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "axes.labelpad": 2,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
})

# NPG palette — identical to _regenerate_paper_figures.py so all data-driven
# figures share one restrained family with ours as the red hero signal.
NPG = {
    'red':    '#E64B35', 'blue':   '#4DBBD5', 'green':  '#00A087',
    'navy':   '#3C5488', 'orange': '#F39B7F', 'gray':   '#8491B4',
    'teal':   '#91D1C2', 'purple': '#7E6148',
}

ROOT = "experiment_results"
FIG_DIR = "figures"
# (环境, 该环境种子数)：grid2d/uav3d 为 5 seeds，warehouse 为 3 seeds
ENVS = [("grid2d", 5), ("uav3d", 5), ("warehouse", 3)]
ENV_LABEL = {"grid2d": "2D Grid (4 agents)", "uav3d": "UAV 3D (3 UAVs)",
             "warehouse": "Warehouse (6 agents)"}
# Method order matches main_results: baselines first, ours last (visual emphasis).
METHODS = ["cbs", "maddpg", "mappo_lagrangian", "macpo", "gcbf_plus",
           "hmarl_cbf", "dcmarlcbf"]
METHOD_LABEL = {
    "dcmarlcbf": "DC-MARL-CBF (ours)",
    "cbs": "CBS",
    "gcbf_plus": "GCBF+",
    "hmarl_cbf": "HMARL-CBF",
    "macpo": "MACPO",
    "maddpg": "MADDPG",
    "mappo_lagrangian": "MAPPO-Lag.",
}
COLORS = {
    "dcmarlcbf": NPG['red'],
    "cbs": NPG['blue'],
    "gcbf_plus": NPG['gray'],
    "hmarl_cbf": NPG['teal'],
    "macpo": NPG['orange'],
    "maddpg": NPG['green'],
    "mappo_lagrangian": NPG['navy'],
}


def load_eval_curves(env, method, n_seeds):
    """返回 (iters, values_matrix) 或 None。排除 checkpoint='best' 行。"""
    common_iters = None
    per_seed = []
    for s in range(n_seeds):
        path = os.path.join(ROOT, env, method, f"seed_{s}", "eval_log.jsonl")
        if not os.path.isfile(path):
            continue
        iters, vals = [], []
        for line in open(path):
            j = json.loads(line)
            if j.get("checkpoint") == "best":
                continue
            iters.append(j["iteration"])
            vals.append(j.get("success_rate"))
        if not iters:
            continue
        if common_iters is None:
            common_iters = np.unique(np.array(iters))
        vals_interp = np.interp(common_iters, np.array(iters), np.array(vals))
        per_seed.append(vals_interp)
    if common_iters is None or not per_seed:
        return None, None
    return common_iters, np.vstack(per_seed)


def plot_env(env, metric, n_seeds, out_dir):
    fig, ax = plt.subplots(figsize=(8, 5))
    for m in METHODS:
        rows, mats = load_eval_curves(env, m, n_seeds)
        if rows is None or mats.shape[0] < 1:
            continue
        mean = mats.mean(axis=0)
        std = mats.std(axis=0)
        label = METHOD_LABEL[m]
        ax.plot(rows, mean, color=COLORS[m], lw=2, label=label, marker="o", ms=4)
        ax.fill_between(rows, mean - std, mean + std, color=COLORS[m], alpha=0.15)
    ax.set_xlabel("Training iterations")
    ylab = {"success_rate": "Success rate (%)", "collision_rate": "Collision rate"}
    ax.set_ylabel(ylab[metric])
    ax.set_title(f"{env} - {ylab[metric]}")
    ax.grid(alpha=0.3)
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    out = os.path.join(out_dir, f"{env}_{metric}.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"saved {out}")


def _draw_axis(ax, env, n_seeds, metric, with_legend, panel_label):
    """在单个子图上画某环境某指标的全部方法曲线。"""
    ylab = {"success_rate": "Success rate (%)", "collision_rate": "Collision rate"}
    for m in METHODS:
        rows, mats = load_eval_curves(env, m, n_seeds)
        if rows is None or mats.shape[0] < 1:
            continue
        mean = mats.mean(axis=0)
        std = mats.std(axis=0)
        is_ours = (m == "dcmarlcbf")
        ax.plot(rows, mean, color=COLORS[m], lw=1.15 if is_ours else 0.8,
                label=METHOD_LABEL[m], zorder=4 if is_ours else 3)
        ax.fill_between(rows, mean - std, mean + std, color=COLORS[m],
                        alpha=0.16 if is_ours else 0.10,
                        zorder=2 if is_ours else 1)
    ax.set_xlabel("Training iterations")
    ax.set_ylabel(ylab[metric])
    ax.set_xticks([1000, 2000, 3000, 4000, 5000])
    ax.grid(axis="y", alpha=0.2, lw=0.3, zorder=0)
    ax.set_axisbelow(True)
    ax.text(0.02, 0.97, panel_label, transform=ax.transAxes, fontsize=8,
            fontweight="bold", va="top", ha="left")
    if with_legend:
        ax.legend(loc="lower right", fontsize=5.2, frameon=False,
                  ncol=2, handlelength=1.3, columnspacing=0.8, borderpad=0.3)


def plot_appendix_figure():
    """附录组合图：2 行（success rate / collision rate）× 3 列（环境），输出矢量 PDF。"""
    os.makedirs(FIG_DIR, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(6.85, 3.7))
    fig.subplots_adjust(hspace=0.55, wspace=0.32)
    panel_idx = 0
    for col, (env, n_seeds) in enumerate(ENVS):
        for row, metric in enumerate(["success_rate", "collision_rate"]):
            ax = axes[row, col]
            _draw_axis(ax, env, n_seeds, metric,
                       with_legend=(row == 0 and col == 2),
                       panel_label=chr(97 + panel_idx))
            panel_idx += 1
            if row == 0:
                ax.set_title(ENV_LABEL[env], fontsize=7, fontweight="bold", pad=4)
            ax.text(0.98, 0.03, f"n={n_seeds}", transform=ax.transAxes,
                    fontsize=5.2, va="bottom", ha="right", color="#767676")
    pdf = os.path.join(FIG_DIR, "training_curves.pdf")
    png = os.path.join(FIG_DIR, "training_curves.png")
    fig.savefig(pdf)
    fig.savefig(png, dpi=300)
    plt.close(fig)
    print(f"saved {pdf}")
    print(f"saved {png}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", nargs="+", default=None)
    ap.add_argument("--seeds", type=int, default=None)
    args = ap.parse_args()
    if args.env:
        envs = [(e, args.seeds or dict(ENVS).get(e, 5)) for e in args.env]
    else:
        envs = ENVS
    out_dir = os.path.join(ROOT, "figures")
    os.makedirs(out_dir, exist_ok=True)
    for env, n_seeds in envs:
        for metric in ["success_rate", "collision_rate"]:
            plot_env(env, metric, n_seeds, out_dir)
    plot_appendix_figure()
    print("ALL FIGURES DONE")


if __name__ == "__main__":
    main()
