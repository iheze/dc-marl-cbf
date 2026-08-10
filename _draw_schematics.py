# -*- coding: utf-8 -*-
"""Redraw the two architecture schematics (framework, gnn_cbf) in Nature style.

These are pure schematic diagrams (no experimental data) drawn entirely with
matplotlib patches, so they stay vector, editable (pdf.fonttype=42), and
visually consistent with the data-driven figures.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
from pathlib import Path

# --- Unified Nature-style rcParams (consistent with other figure scripts) ---
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "font.size": 7,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
})

NPG = {
    'red': '#E64B35', 'blue': '#4DBBD5', 'green': '#00A087',
    'navy': '#3C5488', 'orange': '#F39B7F', 'gray': '#8491B4',
    'teal': '#91D1C2', 'purple': '#7E6148',
    'light_bg': '#F7F7FA', 'panel_bg': '#F2F2F5',
}

OUT = Path(r"C:\Users\Administrator\Documents\QoderCN\2026-07-21\chat-1\paper\figures")


def _box(ax, x, y, w, h, text, fc='white', ec=NPG['navy'], lw=0.9,
         fontsize=6.5, fontweight='normal', textcolor='#272727', rounding=0.02):
    """Draw a rounded box with centred text. Coordinates in 0-100 space."""
    box = FancyBboxPatch((x, y), w, h,
                         boxstyle=f"round,pad={rounding},rounding_size=0.8",
                         fc=fc, ec=ec, lw=lw, zorder=3)
    ax.add_patch(box)
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center',
            fontsize=fontsize, fontweight=fontweight, color=textcolor, zorder=4)
    return box


def _arrow(ax, x1, y1, x2, y2, color=NPG['navy'], lw=0.9, style='-|>',
           mutation_scale=7, connectionstyle='arc3,rad=0', zorder=2, alpha=1.0):
    """Draw a styled arrow between two points."""
    ar = FancyArrowPatch((x1, y1), (x2, y2),
                         arrowstyle=style, mutation_scale=mutation_scale,
                         color=color, lw=lw, zorder=zorder, alpha=alpha,
                         connectionstyle=connectionstyle,
                         shrinkA=1.5, shrinkB=1.5)
    ax.add_patch(ar)
    return ar


def _panel_bg(ax, x, y, w, h, title, fc=NPG['light_bg'], ec='#D0D0D8'):
    """Light background panel with a title."""
    bg = FancyBboxPatch((x, y), w, h,
                        boxstyle="round,pad=0.02,rounding_size=1.2",
                        fc=fc, ec=ec, lw=0.5, zorder=0)
    ax.add_patch(bg)
    ax.text(x + w / 2, y + h - 2.2, title, ha='center', va='top',
            fontsize=7.5, fontweight='bold', color='#272727', zorder=1)


# =============================================================================
# Figure 1: framework.pdf — Training (centralised) vs Execution (decentralised)
# =============================================================================
fig, ax = plt.subplots(figsize=(6.85, 3.0))
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.set_aspect('auto')
ax.axis('off')

# --- Left panel: Training (centralised) ---
_panel_bg(ax, 1, 4, 46, 92, 'Training  (centralised)')

# Centralised critic
_box(ax, 9, 74, 30, 9, r'Centralised Critic  $Q_{\omega}(s, a)$',
     fc='#E8EDF5', ec=NPG['navy'], lw=1.1, fontweight='bold')

# Global state
_box(ax, 9, 60, 30, 7, r'Global State  $s = (o_1, \dots, o_N)$',
     fc='white', ec=NPG['gray'], fontsize=6)

# Joint action
_box(ax, 9, 47, 30, 7, r'Joint Action  $a = (a_1, \dots, a_N)$',
     fc='white', ec=NPG['gray'], fontsize=6)

# Agent policies (3 representative)
for i, yy in enumerate([34, 26, 18]):
    _box(ax, 9, yy, 13, 6, rf'Agent ${i+1}$' + '\n' + r'$\pi_{\theta_' + str(i+1) + r'}$',
         fc='#E8F4F8', ec=NPG['blue'], fontsize=5.6, rounding=0.015)
    _box(ax, 26, yy, 13, 6, rf'Agent ${i+4}$' + '\n' + r'$\pi_{\theta_' + str(i+4) + r'}$',
         fc='#E8F4F8', ec=NPG['blue'], fontsize=5.6, rounding=0.015)

# Legend box for "N agents"
ax.text(24, 11.5, r'$\vdots$  ($N$ agents)', ha='center', va='center',
        fontsize=6, color=NPG['gray'], style='italic')

# Arrows: agents → joint action → global state → critic
_arrow(ax, 32.5, 40, 20, 47, color=NPG['gray'])   # agent → joint action
_arrow(ax, 24, 54, 24, 60, color=NPG['gray'])      # joint action → global state
_arrow(ax, 24, 67, 24, 74, color=NPG['navy'])      # global state → critic

# Policy gradient (dashed, red) critic → agents
_arrow(ax, 16, 74, 16, 40, color=NPG['red'], lw=0.8, style='-|>',
       connectionstyle='arc3,rad=-0.15', alpha=0.85)
ax.text(8.5, 58, r'$\nabla_\theta$' + '\n(policy\ngradient)',
        ha='center', va='center', fontsize=5.4, color=NPG['red'])

# --- Right panel: Execution (decentralised) ---
_panel_bg(ax, 53, 4, 46, 92, 'Execution  (decentralised)')

# Three agent pipelines
pipe_x = [57, 57, 57]
pipe_y = [70, 45, 20]
agent_labels = [r'Agent $i$', r'Agent $j$', r'Agent $k$']

for idx, (py, lab) in enumerate(zip(pipe_y, agent_labels)):
    # Local obs
    _box(ax, 56, py, 11, 7, lab + '\n' + r'$o_i$',
         fc='#F5F5F5', ec=NPG['gray'], fontsize=5.6, rounding=0.015)
    # Policy
    _box(ax, 70, py, 11, 7, r'Local Policy' + '\n' + r'$\pi_{\theta_i}(\cdot|o_i)$',
         fc='#E8F4F8', ec=NPG['blue'], fontsize=5.3, rounding=0.015)
    # CBF-QP safety filter
    _box(ax, 84, py, 11, 7, 'CBF-QP\nSafety Filter',
         fc='#FBEAE8', ec=NPG['red'], fontsize=5.3, fontweight='bold', rounding=0.015)
    # Arrows along pipeline
    _arrow(ax, 67, py + 3.5, 70, py + 3.5, color=NPG['gray'])
    _arrow(ax, 81, py + 3.5, 84, py + 3.5, color=NPG['blue'])
    # Safe action output
    _arrow(ax, 95, py + 3.5, 97.5, py + 3.5, color=NPG['red'])
    ax.text(97.5, py + 5.5, r'$a_i^{\mathrm{safe}}$', fontsize=5.6,
            color=NPG['red'], ha='left', va='center')

# Neighbour communication (dashed bi-directional)
for a, b in [(0, 1), (1, 2)]:
    _arrow(ax, 61.5, pipe_y[a] + 7, 61.5, pipe_y[b],
           color=NPG['teal'], lw=0.7, style='<->', mutation_scale=6,
           connectionstyle='arc3,rad=0.12', alpha=0.8)

ax.text(61.5, 57.5, 'neighbour\ncomm.', ha='center', va='center',
        fontsize=5, color=NPG['teal'], style='italic')
ax.text(61.5, 32.5, 'neighbour\ncomm.', ha='center', va='center',
        fontsize=5, color=NPG['teal'], style='italic')

# CTDE label between panels
ax.text(50, 50, 'CTDE', ha='center', va='center', fontsize=8,
        fontweight='bold', color=NPG['navy'], rotation=90)
ax.text(50, 42, '(transfer)', ha='center', va='center', fontsize=5,
        color=NPG['gray'], rotation=90)

plt.savefig(OUT / 'framework.pdf')
plt.savefig(OUT / 'framework.png')
plt.close()
print('1/2 framework')


# =============================================================================
# Figure 2: gnn_cbf.pdf — Adaptive GNN-CBF architecture pipeline
# =============================================================================
fig, ax = plt.subplots(figsize=(6.85, 2.6))
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.set_aspect('auto')
ax.axis('off')

# --- Input block (left) ---
_box(ax, 1, 55, 13, 30, r'Ego obs $o_i$',
     fc='#F5F5F5', ec=NPG['gray'], fontsize=6, rounding=0.02)
_box(ax, 1, 18, 13, 28, r'Neighbour obs' + '\n' + r'$\{o_j\}_{j\in\mathcal{N}_i}$',
     fc='#F5F5F5', ec=NPG['gray'], fontsize=5.6, rounding=0.02)

# Edge features note
ax.text(7.5, 50, r'edge $e_{ij}$', ha='center', va='center',
        fontsize=5, color=NPG['gray'], style='italic')

# --- Input embedding ---
_box(ax, 17, 38, 11, 24, 'Input\nEmbed',
     fc='#E8EDF5', ec=NPG['navy'], fontsize=6, rounding=0.02)

# --- L graph attention layers (stacked) ---
layer_x = 32
layer_w = 13
for layer in range(3):
    yy = 62 - layer * 16
    fc = '#E8F4F8' if layer == 0 else '#D6ECF2'
    _box(ax, layer_x, yy, layer_w, 12,
         f'GAT Layer\n' + r'$\ell=' + str(layer+1) + r'$',
         fc=fc, ec=NPG['blue'], fontsize=5.6, rounding=0.02)
    # attention symbol
    ax.text(layer_x + layer_w + 1.5, yy + 6, r'$\alpha_{ij}^{(' + str(layer+1) + r')}$',
            fontsize=5, color=NPG['blue'], va='center')

# connecting arrows between layers
for layer in range(2):
    yy_top = 62 - layer * 16
    yy_bot = 62 - (layer + 1) * 16
    _arrow(ax, layer_x + layer_w / 2, yy_top, layer_x + layer_w / 2, yy_bot + 12,
           color=NPG['blue'], lw=0.7)

# Input → embed → first layer
_arrow(ax, 14, 67, 17, 55, color=NPG['gray'])
_arrow(ax, 14, 30, 17, 45, color=NPG['gray'])
_arrow(ax, 28, 50, 32, 68, color=NPG['navy'])

# --- Node embedding h_i^(L) ---
_box(ax, 48, 44, 11, 14, r'Node Embed' + '\n' + r'$h_i^{(L)}$',
     fc='#E8EDF5', ec=NPG['navy'], fontsize=5.8, rounding=0.02)
_arrow(ax, 45, 50, 48, 51, color=NPG['blue'])

# --- Output MLP → Δh_i ---
_box(ax, 62, 44, 11, 14, 'Output\nMLP',
     fc='#E8F4F8', ec=NPG['blue'], fontsize=6, rounding=0.02)
_arrow(ax, 59, 51, 62, 51, color=NPG['navy'])

# Δh_i output
_box(ax, 76, 56, 10, 10, r'$\Delta h_i$',
     fc='white', ec=NPG['blue'], fontsize=6.5, fontweight='bold', rounding=0.02)
_arrow(ax, 73, 55, 76, 60, color=NPG['blue'])

# --- h_base,i (min-distance base barrier) ---
_box(ax, 76, 30, 10, 10, r'$h_{\mathrm{base},i}$' + '\n(min-dist)',
     fc='#F5F5F5', ec=NPG['gray'], fontsize=5.3, rounding=0.02)
ax.text(81, 25, r'$\min_{j}\|p_i{-}p_j\|{-}d_{\mathrm{safe}}$',
        ha='center', va='center', fontsize=4.8, color=NPG['gray'])

# --- Sum node ⊕ ---
circle = Circle((91, 51), 3.2, fc='white', ec=NPG['red'], lw=1.0, zorder=3)
ax.add_patch(circle)
ax.text(91, 51, r'$\oplus$', ha='center', va='center', fontsize=8,
        fontweight='bold', color=NPG['red'], zorder=4)

_arrow(ax, 86, 61, 89, 53, color=NPG['blue'])     # Δh → ⊕
_arrow(ax, 86, 35, 89, 49, color=NPG['gray'])      # h_base → ⊕

# --- Adaptive barrier h_θ(s_i) → CBF-QP ---
_box(ax, 80, 8, 18, 9, r'Adaptive Barrier  $h_\theta(s_i)$',
     fc='#FBEAE8', ec=NPG['red'], fontsize=6, fontweight='bold', rounding=0.02)
_arrow(ax, 91, 48, 91, 17, color=NPG['red'], lw=1.0)

# CBF-QP label below
ax.text(50, 2.5, r'$\to$ CBF-QP constraint:  $h_\theta(s_i) \geq 0$',
        ha='center', va='center', fontsize=6, color=NPG['red'], fontweight='bold')

plt.savefig(OUT / 'gnn_cbf.pdf')
plt.savefig(OUT / 'gnn_cbf.png')
plt.close()
print('2/2 gnn_cbf')
print('Done.')
