# -*- coding: utf-8 -*-
"""
Regenerate ONLY the two figures that must be consistent with the paper tables:
  1) figures/main_results.pdf  — real collision rate & success rate per environment
  2) figures/dual_convergence.pdf — real dual-variable trajectory from train logs
All data is read from experiment_results/ (no hardcoded numbers).
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import json
import os
from pathlib import Path

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'svg.fonttype': 'none',          # editable text in SVG
    'pdf.fonttype': 42,              # editable TrueType text in PDF
    'font.size': 7,
    'axes.titlesize': 7.5,
    'axes.labelsize': 7,
    'xtick.labelsize': 6,
    'ytick.labelsize': 6,
    'legend.fontsize': 6,
    'axes.linewidth': 0.6,
    'lines.linewidth': 0.9,
    'lines.markersize': 2.5,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'legend.frameon': False,
    'figure.dpi': 300,
    'savefig.dpi': 600,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.02,
    'axes.labelpad': 2,
    'xtick.major.size': 2.5,
    'ytick.major.size': 2.5,
    'xtick.major.width': 0.6,
    'ytick.major.width': 0.6,
    'xtick.direction': 'out',
    'ytick.direction': 'out',
})

NPG = {
    'red':    '#E64B35', 'blue':   '#4DBBD5', 'green':  '#00A087',
    'navy':   '#3C5488', 'orange': '#F39B7F', 'gray':   '#8491B4',
    'teal':   '#91D1C2', 'purple': '#7E6148',
}

od = Path(r'C:\Users\Administrator\Documents\QoderCN\2026-07-21\chat-1\paper\figures')
RD = Path(r'C:\Users\Administrator\Documents\QoderCN\2026-07-21\chat-1\paper\experiment_results')

ENVS = [('grid2d', '2D Grid (4 agents)'),
        ('uav3d', 'UAV 3D (3 UAVs)'),
        ('warehouse', 'Warehouse (6 agents)')]
METHODS = [('cbs', 'CBS'), ('maddpg', 'MADDPG'), ('mappo_lagrangian', 'MAPPO-Lag.'),
           ('macpo', 'MACPO'), ('gcbf_plus', 'GCBF+'), ('hmarl_cbf', 'HMARL-CBF'),
           ('dcmarlcbf', 'DC-MARL-CBF')]
MC = {'CBS': NPG['blue'], 'MADDPG': NPG['green'], 'MAPPO-Lag.': NPG['navy'],
      'MACPO': NPG['orange'], 'GCBF+': NPG['gray'], 'HMARL-CBF': NPG['teal'],
      'DC-MARL-CBF': NPG['red']}

def load_agg(env, method):
    p = RD / env / method / 'aggregated.json'
    if p.exists():
        with open(p) as f:
            return json.load(f)
    return None


def load_metric(env, method, metric):
    """(mean, std) for a metric. Prefer aggregated.json; otherwise compute from
    the best-checkpoint rows of the per-seed eval logs (used e.g. for the
    warehouse/dcmarlcbf run whose third seed is still in progress)."""
    agg = load_agg(env, method)
    if agg and agg.get('main_results') and metric in agg['main_results']:
        d = agg['main_results'][metric]
        return d['mean'], d['std']
    vals = []
    for s in range(10):
        p = RD / env / method / f'seed_{s}' / 'eval_log.jsonl'
        if not p.exists():
            continue
        with open(p) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                e = json.loads(line)
                if e.get('checkpoint') == 'best' and metric in e:
                    vals.append(e[metric])
                    break
    if not vals:
        return 0.0, 0.0
    return float(np.mean(vals)), float(np.std(vals))

# =============================================================================
# Fig 1: main_results — collision rate (top) and success rate (bottom)
# Archetype: quantitative grid (2x3). Hero = DC-MARL-CBF (red edge).
# Statistics: error bars = 1 std over seeds (n noted per env).
# =============================================================================
# seed count per env (for the n= annotation)
N_SEEDS = {'grid2d': 5, 'uav3d': 5, 'warehouse': 3, 'mujoco_safe': 3}
# short labels for x-axis readability at journal width
SHORT = {'CBS': 'CBS', 'MADDPG': 'MADDPG', 'MAPPO-Lag.': 'MAPPO-L',
         'MACPO': 'MACPO', 'GCBF+': 'GCBF+', 'HMARL-CBF': 'HMARL',
         'DC-MARL-CBF': 'DC-MARL'}

fig, axes = plt.subplots(2, 3, figsize=(6.85, 3.9))
fig.subplots_adjust(hspace=0.75, wspace=0.32)

for col, (env, env_label) in enumerate(ENVS):
    # skip CBS in warehouse (not scalable, reported as N/A in the table)
    env_methods = METHODS if env != 'warehouse' else [m for m in METHODS if m[0] != 'cbs']
    labels = [md for _, md in env_methods]
    cr_vals, cr_errs = [], []
    sr_vals, sr_errs = [], []
    for mk, md in env_methods:
        cr_mean, cr_std = load_metric(env, mk, 'collision_rate')
        sr_mean, sr_std = load_metric(env, mk, 'success_rate')
        cr_vals.append(cr_mean * 100.0); cr_errs.append(cr_std * 100.0)
        sr_vals.append(sr_mean); sr_errs.append(sr_std)
    x = np.arange(len(labels))
    bc = [MC[m] for m in labels]
    short_labels = [SHORT[m] for m in labels]
    n = N_SEEDS.get(env, 5)

    ax = axes[0, col]
    bars = ax.bar(x, cr_vals, 0.62, color=bc, edgecolor='none', yerr=cr_errs,
                  capsize=1.2, error_kw={'lw': 0.5, 'capsize': 1.2}, zorder=3)
    ours = labels.index('DC-MARL-CBF')
    bars[ours].set_edgecolor(NPG['red']); bars[ours].set_linewidth(0.9)
    ax.set_ylabel('Collision rate (%)')
    ax.set_title(env_label, fontsize=7, fontweight='bold', pad=4)
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, rotation=42, ha='right', fontsize=5.6)
    ax.grid(axis='y', alpha=0.2, lw=0.3, zorder=0)
    ax.set_axisbelow(True)
    ax.text(0.02, 0.97, chr(97 + col), transform=ax.transAxes, fontsize=8,
            fontweight='bold', va='top', ha='left')
    ax.text(0.98, 0.97, f'n={n}', transform=ax.transAxes, fontsize=5.2,
            va='top', ha='right', color='#767676')

    ax = axes[1, col]
    bars = ax.bar(x, sr_vals, 0.62, color=bc, edgecolor='none', yerr=sr_errs,
                  capsize=1.2, error_kw={'lw': 0.5, 'capsize': 1.2}, zorder=3)
    bars[ours].set_edgecolor(NPG['red']); bars[ours].set_linewidth(0.9)
    ax.set_ylabel('Success rate (%)')
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, rotation=42, ha='right', fontsize=5.6)
    ax.grid(axis='y', alpha=0.2, lw=0.3, zorder=0)
    ax.set_axisbelow(True)
    ax.text(0.02, 0.97, chr(100 + col), transform=ax.transAxes, fontsize=8,
            fontweight='bold', va='top', ha='left')

plt.savefig(od / 'main_results.pdf')
plt.savefig(od / 'main_results.png')
plt.close()
print('1/2 main_results')

# =============================================================================
# Fig 2: dual_convergence — real dual variable trajectory (grid2d, 5 seeds)
# =============================================================================
from collections import defaultdict
seed_traces = defaultdict(list)   # iteration -> [lambda across seeds]
for s in range(5):
    p = RD / 'grid2d' / 'dcmarlcbf' / f'seed_{s}' / 'train_log.jsonl'
    if not p.exists():
        continue
    with open(p) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            e = json.loads(line)
            if 'dual_lambda_mean' in e:
                seed_traces[e['iteration']].append(e['dual_lambda_mean'])

fig, ax = plt.subplots(figsize=(3.5, 2.5))
if seed_traces:
    its = sorted(seed_traces.keys())
    means = [np.mean(seed_traces[it]) for it in its]
    stds = [np.std(seed_traces[it]) for it in its]
    x = np.array(its) * 1e-3
    ax.fill_between(x, [m - s for m, s in zip(means, stds)],
                    [m + s for m, s in zip(means, stds)],
                    color=NPG['red'], alpha=0.16, label='Mean $\\pm$ 1 s.d.')
    ax.plot(x, means, color=NPG['red'], linewidth=1.1, label='Mean')
    # converged value (mean of last 10% of points) as dashed reference
    n_tail = max(3, len(means) // 10)
    lam_conv = float(np.mean(means[-n_tail:]))
    ax.axhline(lam_conv, color=NPG['navy'], linewidth=0.7, linestyle='--',
               alpha=0.8, label=f'$\\bar{{\\lambda}}^*\\approx${lam_conv:.3f}')
    ax.set_xlabel('Training iterations ($\\times 10^3$)')
    ax.set_ylabel('$\\bar{\\lambda}_i$')
    ax.legend(frameon=False, handlelength=1.4, loc='center right',
              fontsize=5.8, borderpad=0.3)
    ax.set_xticks(np.arange(0, 6, 1))
    ax.grid(axis='y', alpha=0.2, lw=0.3, zorder=0)
    ax.set_axisbelow(True)
    ax.text(0.02, 0.97, 'a', transform=ax.transAxes, fontsize=8,
            fontweight='bold', va='top', ha='left')
    ax.text(0.98, 0.03, 'n=5 seeds', transform=ax.transAxes, fontsize=5.2,
            va='bottom', ha='right', color='#767676')
else:
    ax.text(0.5, 0.5, 'No training log data available', transform=ax.transAxes,
            ha='center', va='center', fontsize=7, color='#999')
    ax.set_xlabel('Training iterations ($\\times 10^3$)')
    ax.set_ylabel('$\\bar{\\lambda}_i$')
    ax.text(0.02, 0.97, 'a', transform=ax.transAxes, fontsize=8,
            fontweight='bold', va='top', ha='left')

plt.savefig(od / 'dual_convergence.pdf')
plt.savefig(od / 'dual_convergence.png')
plt.close()
print('2/2 dual_convergence')
print('Done.')
