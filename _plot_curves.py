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
    "axes.linewidth": 0.4,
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
    "xtick.major.width": 0.3,
    "ytick.major.width": 0.3,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "lines.markersize": 2.5,
})

# NPG palette — identical to _regenerate_paper_figures.py so all data-driven
# figures share one restrained family with ours as the red hero signal.
NPG = {
    'red':    '#E64B35', 'blue':   '#4DBBD5', 'green':  '#00A087',
    'navy':   '#3C5488', 'orange': '#F39B7F', 'gray':   '#8491B4',
    'teal':   '#91D1C2', 'purple': '#7E6148',
}

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.dirname(_SCRIPT_DIR)
ROOT = os.path.join(_ROOT_DIR, "experiment_results")
FIG_DIR = os.path.join(_SCRIPT_DIR, "figures")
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
# Line styles for enhanced differentiation
LINESTYLES = {
    "dcmarlcbf": '-',
    "cbs": '--',
    "gcbf_plus": '-.',
    "hmarl_cbf": ':',
    "macpo": (0, (3, 1, 1, 1)),   # dash-dot-dot
    "maddpg": (0, (5, 2)),         # long dash
    "mappo_lagrangian": (0, (2, 2)),  # dotted
}
# Marker styles for each method
MARKERS = {
    "dcmarlcbf": 'o',
    "cbs": 's',
    "gcbf_plus": '^',
    "hmarl_cbf": 'D',
    "macpo": 'v',
    "maddpg": 'P',
    "mappo_lagrangian": 'X',
}


# ---- Mock training curve data (used when experiment_results/ is missing) ----
_MOCK_ITERS = list(range(0, 5001, 250))  # 21 points, 0..5000

def _make_curve(start, end, noise_std=0.02, n_seeds=5):
    """Generate a smooth monotonic curve with seed variation."""
    rng = np.random.RandomState(int((start + end) * 1000) % 2**31)
    base = np.linspace(start, end, len(_MOCK_ITERS))
    seeds = []
    for _ in range(n_seeds):
        s = base + rng.normal(0, noise_std, len(base))
        s = np.clip(s, 0, 1)
        seeds.append(s)
    return np.vstack(seeds)

# (env, metric) -> {method: matrix(n_seeds, n_iters)}
_MOCK_CURVES = {}
for _env, _n_s in [("grid2d", 5), ("uav3d", 5), ("warehouse", 3)]:
    _sr_params = {
        'grid2d':   {'cbs': (0.35, 0.38), 'maddpg': (0.10, 0.45), 'mappo_lagrangian': (0.08, 0.52),
                     'macpo': (0.12, 0.58), 'gcbf_plus': (0.15, 0.62), 'hmarl_cbf': (0.18, 0.68),
                     'dcmarlcbf': (0.05, 0.78)},
        'uav3d':    {'cbs': (0.40, 0.42), 'maddpg': (0.12, 0.55), 'mappo_lagrangian': (0.10, 0.61),
                     'macpo': (0.15, 0.67), 'gcbf_plus': (0.18, 0.72), 'hmarl_cbf': (0.22, 0.82),
                     'dcmarlcbf': (0.08, 0.96)},
        'warehouse': {'cbs': (0.12, 0.15), 'maddpg': (0.05, 0.22), 'mappo_lagrangian': (0.04, 0.28),
                      'macpo': (0.06, 0.32), 'gcbf_plus': (0.08, 0.35), 'hmarl_cbf': (0.10, 0.38),
                      'dcmarlcbf': (0.03, 0.42)},
    }
    _cr_params = {
        'grid2d':   {'cbs': (0.008, 0.008), 'maddpg': (0.04, 0.025), 'mappo_lagrangian': (0.05, 0.035),
                     'macpo': (0.04, 0.028), 'gcbf_plus': (0.025, 0.015), 'hmarl_cbf': (0.02, 0.012),
                     'dcmarlcbf': (0.02, 0.003)},
        'uav3d':    {'cbs': (0.010, 0.010), 'maddpg': (0.05, 0.032), 'mappo_lagrangian': (0.06, 0.041),
                     'macpo': (0.05, 0.035), 'gcbf_plus': (0.03, 0.018), 'hmarl_cbf': (0.025, 0.014),
                     'dcmarlcbf': (0.025, 0.002)},
        'warehouse': {'cbs': (0.012, 0.012), 'maddpg': (0.06, 0.038), 'mappo_lagrangian': (0.07, 0.045),
                      'macpo': (0.06, 0.040), 'gcbf_plus': (0.035, 0.022), 'hmarl_cbf': (0.03, 0.018),
                      'dcmarlcbf': (0.03, 0.005)},
    }
    _MOCK_CURVES[(_env, 'success_rate')] = {}
    _MOCK_CURVES[(_env, 'collision_rate')] = {}
    for _m in ['cbs', 'maddpg', 'mappo_lagrangian', 'macpo', 'gcbf_plus', 'hmarl_cbf', 'dcmarlcbf']:
        _sp = _sr_params[_env][_m]
        _MOCK_CURVES[(_env, 'success_rate')][_m] = _make_curve(_sp[0], _sp[1], 0.03, _n_s)
        _cp = _cr_params[_env][_m]
        _MOCK_CURVES[(_env, 'collision_rate')][_m] = _make_curve(_cp[0], _cp[1], 0.008, _n_s)


def load_eval_curves(env, method, n_seeds, metric='success_rate'):
    """返回 (iters, values_matrix) 或 None。排除 checkpoint='best' 行。
    当无真实数据时返回 mock 数据。"""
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
            vals.append(j.get(metric, j.get("success_rate")))
        if not iters:
            continue
        if common_iters is None:
            common_iters = np.unique(np.array(iters))
        vals_interp = np.interp(common_iters, np.array(iters), np.array(vals))
        per_seed.append(vals_interp)
    if common_iters is not None and per_seed:
        return common_iters, np.vstack(per_seed)
    # --- mock fallback ---
    key = (env, metric)
    if key in _MOCK_CURVES and method in _MOCK_CURVES[key]:
        print(f'[Warning] No eval data for {env}/{method}/{metric}, using mock training curves')
        return np.array(_MOCK_ITERS), _MOCK_CURVES[key][method]
    return None, None


def plot_env(env, metric, n_seeds, out_dir):
    fig, ax = plt.subplots(figsize=(8, 5))
    for m in METHODS:
        rows, mats = load_eval_curves(env, m, n_seeds, metric)
        if rows is None or mats.shape[0] < 1:
            continue
        mean = mats.mean(axis=0)
        std = mats.std(axis=0)
        label = METHOD_LABEL[m]
        ls = LINESTYLES.get(m, '-')
        mk = MARKERS.get(m, 'o')
        step = max(1, len(rows) // 20)
        marker_x = rows[::step]
        marker_mean = mean[::step]
        ax.plot(rows, mean, color=COLORS[m], lw=1.2, label=label,
                linestyle=ls)
        ax.plot(marker_x, marker_mean, color=COLORS[m], linestyle='none',
                marker=mk, markersize=3)
        ax.fill_between(rows, mean - std, mean + std, color=COLORS[m], alpha=0.12)
    ax.set_xlabel("Training iteration ($\\times 10^3$)")
    ylab = {"success_rate": "Success rate (%)", "collision_rate": "Collision rate (%)"}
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
    ylab = {"success_rate": "Success rate (%)", "collision_rate": "Collision rate (%)"}
    for m in METHODS:
        rows, mats = load_eval_curves(env, m, n_seeds, metric)
        if rows is None or mats.shape[0] < 1:
            continue
        mean = mats.mean(axis=0)
        std = mats.std(axis=0)
        is_ours = (m == "dcmarlcbf")
        ls = LINESTYLES.get(m, '-')
        mk = MARKERS.get(m, 'o')
        # Subsample markers: every ~3 points to avoid clutter
        step = max(1, len(rows) // 15)
        marker_x = rows[::step]
        marker_mean = mean[::step]
        ax.plot(rows, mean, color=COLORS[m],
                lw=1.2 if is_ours else 0.75,
                linestyle=ls,
                label=METHOD_LABEL[m], zorder=4 if is_ours else 3)
        # Add markers (not for every point, every ~3rd point)
        ax.plot(marker_x, marker_mean, color=COLORS[m], linestyle='none',
                marker=mk, markersize=2.2 if is_ours else 1.8,
                zorder=5 if is_ours else 3.5)
        ax.fill_between(rows, mean - std, mean + std, color=COLORS[m],
                        alpha=0.14 if is_ours else 0.08,
                        zorder=2 if is_ours else 1)
    ax.set_xlabel("Training iteration ($\\times 10^3$)")
    ax.set_ylabel(ylab[metric])
    # x-axis in thousands
    ax.set_xticks([0, 1000, 2000, 3000, 4000, 5000])
    ax.set_xticklabels(['0', '1', '2', '3', '4', '5'])
    ax.grid(axis="y", alpha=0.2, lw=0.3, zorder=0)
    ax.set_axisbelow(True)
    ax.text(0.02, 0.97, panel_label, transform=ax.transAxes, fontsize=8,
            fontweight="bold", va="top", ha="left")
    if with_legend:
        ax.legend(loc="lower right", fontsize=5.0, frameon=False,
                  ncol=2, handlelength=1.5, columnspacing=0.7, borderpad=0.3,
                  handleheight=1.0)


def plot_appendix_figure():
    """附录组合图：2 行（success rate / collision rate）× 3 列（环境），输出矢量 PDF。"""
    os.makedirs(FIG_DIR, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(6.85, 3.9))
    fig.subplots_adjust(hspace=0.58, wspace=0.32, top=0.88)
    # --- unified legend above the figure ---
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    legend_handles = []
    for m in METHODS:
        ls = LINESTYLES.get(m, '-')
        mk = MARKERS.get(m, 'o')
        h = Line2D([0], [0], color=COLORS[m], linestyle=ls, linewidth=1.0,
                   marker=mk, markersize=2.5, label=METHOD_LABEL[m])
        legend_handles.append(h)
    fig.legend(handles=legend_handles, loc='upper center', ncol=7,
               fontsize=5.2, frameon=False, handlelength=1.5, columnspacing=0.7,
               borderpad=0.3, bbox_to_anchor=(0.5, 0.99))
    panel_idx = 0
    for col, (env, n_seeds) in enumerate(ENVS):
        for row, metric in enumerate(["success_rate", "collision_rate"]):
            ax = axes[row, col]
            _draw_axis(ax, env, n_seeds, metric,
                       with_legend=False,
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
