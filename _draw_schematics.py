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
           mutation_scale=7, zorder=2, alpha=1.0):
    """Draw a straight arrow between two points."""
    ar = FancyArrowPatch((x1, y1), (x2, y2),
                         arrowstyle=style, mutation_scale=mutation_scale,
                         color=color, lw=lw, zorder=zorder, alpha=alpha,
                         connectionstyle='arc3,rad=0',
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
fig, ax = plt.subplots(figsize=(7.2, 3.4))
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.set_aspect('auto')
ax.axis('off')

# --- Left panel: Training (centralised) ---
_panel_bg(ax, 0.5, 2, 48, 95, 'Training  (centralised)')

# Centralised critic
_box(ax, 7, 80, 34, 9, r'Centralised Critic  $Q_{\omega}(s, a)$',
     fc='#E8EDF5', ec=NPG['navy'], lw=1.1, fontweight='bold')

# Global state
_box(ax, 7, 68, 34, 7, r'Global State  $s = (o_1, \dots, o_N)$',
     fc='white', ec=NPG['gray'], fontsize=6)

# Joint action
_box(ax, 7, 57, 34, 7, r'Joint Action  $a = (a_1, \dots, a_N)$',
     fc='white', ec=NPG['gray'], fontsize=6)

# Agent policies (3 representative)
for i, yy in enumerate([43, 35, 27]):
    _box(ax, 7, yy, 14, 6, rf'Agent ${i+1}$' + '\n' + r'$\pi_{\theta_' + str(i+1) + r'}$',
         fc='#E8F4F8', ec=NPG['blue'], fontsize=5.6, rounding=0.015)
    _box(ax, 27, yy, 14, 6, rf'Agent ${i+4}$' + '\n' + r'$\pi_{\theta_' + str(i+4) + r'}$',
         fc='#E8F4F8', ec=NPG['blue'], fontsize=5.6, rounding=0.015)

# Legend box for "N agents"
ax.text(24, 22, r'$\vdots$  ($N$ agents)', ha='center', va='center',
        fontsize=6, color=NPG['gray'], style='italic')

# --- Dual Variable Update module ---
_box(ax, 7, 8, 34, 10, r'Dual Variable Update  $\lambda \leftarrow \lambda + \eta \, \partial L / \partial \lambda$',
     fc='#FFF5E6', ec='#D4A017', lw=0.9, fontsize=5.4, fontweight='bold', rounding=0.015)

# Arrows: agents → joint action (blue forward data flow)
_arrow(ax, 14, 49, 14, 57, color=NPG['blue'], lw=0.8)    # agent1 → joint action
_arrow(ax, 34, 49, 34, 57, color=NPG['blue'], lw=0.8)    # agent4 → joint action
# joint action → global state (blue forward)
_arrow(ax, 24, 64, 24, 68, color=NPG['blue'], lw=0.8)
# global state → critic (blue forward)
_arrow(ax, 24, 75, 24, 80, color=NPG['blue'], lw=0.8)

# Policy gradient: critic → agents (orange dashed = gradient flow)
# Route: exit Critic left side → down left margin → turn right into Agent 1
_arrow(ax, 7, 84.5, 3.5, 84.5, color=NPG['orange'], lw=0.9, style='-|>', alpha=0.9)  # Critic left edge out (longer)
ax.plot([3.5, 3.5], [84.5, 46], color=NPG['orange'], lw=0.9, linestyle='dashed', alpha=0.9, zorder=2)  # down left margin
ax.annotate('', xy=(7, 46), xytext=(3.5, 46),
            arrowprops=dict(arrowstyle='-|>', color=NPG['orange'], lw=0.9,
                            linestyle='dashed',
                            connectionstyle='arc3,rad=0'), zorder=2)  # turn right into Agent 1
ax.text(1.8, 66, r'$\nabla_\theta$' + '\n(policy\ngradient)',
        ha='center', va='center', fontsize=4.5, color=NPG['orange'])

# Dual variable arrow: critic → dual update (orange dashed gradient)
# Route: exit Critic right side → down right margin → turn left into Dual Variable Update
_arrow(ax, 41, 84.5, 44.5, 84.5, color=NPG['orange'], lw=0.7, style='-|>', alpha=0.8)  # Critic right edge out
ax.plot([44.5, 44.5], [84.5, 13], color=NPG['orange'], lw=0.7, linestyle='dashed', alpha=0.8, zorder=2)  # down right margin
ax.annotate('', xy=(41, 13), xytext=(44.5, 13),
            arrowprops=dict(arrowstyle='-|>', color=NPG['orange'], lw=0.7,
                            linestyle='dashed',
                            connectionstyle='arc3,rad=0'), zorder=2)  # turn left into Dual Update
ax.text(46, 50, r'$\partial L/\partial\lambda$', ha='center', va='center',
        fontsize=4.8, color=NPG['orange'], rotation=90)

# λ feedback from dual update → agents (orange dashed)
# Route: exit Dual Update left side → up left margin → turn right into Agent 1
_arrow(ax, 7, 13, 2, 13, color=NPG['orange'], lw=0.6, style='-|>', alpha=0.7)  # Dual Update left edge out
ax.plot([2, 2], [13, 46], color=NPG['orange'], lw=0.6, linestyle='dashed', alpha=0.7, zorder=2)  # up left margin
ax.annotate('', xy=(7, 46), xytext=(2, 46),
            arrowprops=dict(arrowstyle='-|>', color=NPG['orange'], lw=0.6,
                            linestyle='dashed',
                            connectionstyle='arc3,rad=0'), zorder=2)  # turn right into Agent 1
ax.text(1.0, 30, r'$\lambda$', ha='center', va='center', fontsize=5.5,
        color=NPG['orange'], fontweight='bold')

# --- Right panel: Execution (decentralised) ---
_panel_bg(ax, 52, 2, 47.5, 95, 'Execution  (decentralised)')

# Three agent pipelines
pipe_y = [72, 47, 22]
agent_labels = [r'Agent $i$', r'Agent $j$', r'Agent $k$']
action_labels = [r'$a_i^{\mathrm{safe}}$', r'$a_j^{\mathrm{safe}}$', r'$a_k^{\mathrm{safe}}$']
obs_labels = [r'$o_i$', r'$o_j$', r'$o_k$']

for idx, (py, lab, act_l, obs_l) in enumerate(zip(pipe_y, agent_labels, action_labels, obs_labels)):
    # Local obs
    _box(ax, 54, py, 11, 7, lab + '\n' + obs_l,
         fc='#F5F5F5', ec=NPG['gray'], fontsize=5.6, rounding=0.015)
    # Policy
    _box(ax, 68, py, 12, 7, r'Local Policy' + '\n' + r'$\pi_{\theta_i}(\cdot|o_i)$',
         fc='#E8F4F8', ec=NPG['blue'], fontsize=5.3, rounding=0.015)
    # CBF-QP safety filter
    _box(ax, 83, py, 12, 7, 'CBF-QP\nSafety Filter',
         fc='#FBEAE8', ec=NPG['red'], fontsize=5.3, fontweight='bold', rounding=0.015)
    # Arrows along pipeline (blue forward data flow)
    _arrow(ax, 65, py + 3.5, 68, py + 3.5, color=NPG['blue'], lw=0.8)
    _arrow(ax, 80, py + 3.5, 83, py + 3.5, color=NPG['blue'], lw=0.8)
    # Safe action output (red)
    _arrow(ax, 95, py + 3.5, 98, py + 3.5, color=NPG['red'], lw=0.9)
    ax.text(97.5, py + 3.5, act_l, fontsize=5.6,
            color=NPG['red'], ha='left', va='center', fontweight='bold')

# Neighbour communication (dashed bi-directional) with label
for a, b in [(0, 1), (1, 2)]:
    _arrow(ax, 60, pipe_y[a] + 7, 60, pipe_y[b],
           color=NPG['green'], lw=0.8, style='<->', mutation_scale=6,
           alpha=0.85)

# Neighbour communication labels — placed to the right of the green arrows
ax.text(62.5, 59.5, 'Neighbor\nCommunication', ha='left', va='center',
        fontsize=5, color=NPG['green'], style='italic', fontweight='bold')
ax.text(62.5, 34.5, 'Neighbor\nCommunication', ha='left', va='center',
        fontsize=5, color=NPG['green'], style='italic', fontweight='bold')

# CTDE label between panels — centered in gap, no overlap
ax.text(50.2, 55, 'CTDE', ha='center', va='center', fontsize=6,
        fontweight='bold', color=NPG['navy'], rotation=90)
ax.text(50.2, 44, '(transfer)', ha='center', va='center', fontsize=3.8,
        color=NPG['gray'], rotation=90)

# --- Legend for arrow types ---
ax.plot([55, 60], [88, 88], color=NPG['blue'], lw=1.0, zorder=3)
ax.text(60.5, 88, ' Forward data flow', fontsize=5, va='center', color=NPG['blue'])
ax.plot([55, 60], [85, 85], color=NPG['orange'], lw=1.0, linestyle='dashed', zorder=3)
ax.text(60.5, 85, ' Gradient / dual update', fontsize=5, va='center', color=NPG['orange'])

plt.savefig(OUT / 'framework.pdf')
plt.savefig(OUT / 'framework.png')
plt.close()
print('1/2 framework')


# =============================================================================
# Figure 2: gnn_cbf.pdf — Adaptive GNN-CBF architecture pipeline (horizontal)
# =============================================================================
fig, ax = plt.subplots(figsize=(7.2, 2.8))
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.set_aspect('auto')
ax.axis('off')

# Vertical zones:
#   top 72-88: edge feature modules
#   mid 42-70: main pipeline (horizontal)
#   bot 18-40: h_base, sum, adaptive barrier

# --- Input blocks (left) ---
_box(ax, 0.5, 52, 9, 14, r'Ego obs' + '\n' + r'$o_i$',
     fc='#F5F5F5', ec=NPG['gray'], fontsize=5.8, rounding=0.02)
_box(ax, 0.5, 34, 9, 14, r'Neighbor obs' + '\n' + r'$\{o_j\}_{j\in\mathcal{N}_i}$',
     fc='#F5F5F5', ec=NPG['gray'], fontsize=5.3, rounding=0.02)

# --- Input Embed ---
_box(ax, 12, 46, 9, 14, 'Input\nEmbed',
     fc='#E8EDF5', ec=NPG['navy'], fontsize=6, rounding=0.02)

# Arrows: inputs → embed (converging arrows from both obs boxes into Input Embed)
# Ego obs: right edge (9.5, 59) → right to merge point → down to Input Embed left (12, 53)
ax.plot([9.5, 11], [59, 59], color=NPG['blue'], lw=0.7, zorder=2)
ax.plot([11, 11], [59, 53], color=NPG['blue'], lw=0.7, zorder=2)
ax.plot([11, 12], [53, 53], color=NPG['blue'], lw=0.7, zorder=2)
ax.annotate('', xy=(12, 53), xytext=(11.5, 53),
            arrowprops=dict(arrowstyle='-|>', color=NPG['blue'], lw=0.7,
                            connectionstyle='arc3,rad=0', mutation_scale=12), zorder=2)

# Neighbor obs: right edge (9.5, 41) → right to merge point → up to Input Embed left (12, 53)
ax.plot([9.5, 11], [41, 41], color=NPG['blue'], lw=0.7, zorder=2)
ax.plot([11, 11], [41, 53], color=NPG['blue'], lw=0.7, zorder=2)
ax.plot([11, 12], [53, 53], color=NPG['blue'], lw=0.7, zorder=2)
ax.annotate('', xy=(12, 53), xytext=(11.5, 53),
            arrowprops=dict(arrowstyle='-|>', color=NPG['blue'], lw=0.7,
                            connectionstyle='arc3,rad=0', mutation_scale=12), zorder=2)

# --- Edge Feature module (above first GAT) ---
_box(ax, 23, 76, 14, 9, r'Edge Feature' + '\n' + r'$e_{ij}=\mathrm{MLP}([\Delta p \| \Delta v])$',
     fc='#FFF8E8', ec='#D4A017', fontsize=4.8, rounding=0.015)

# --- GAT Layers (horizontal pipeline) ---
gat_x = [23, 40, 57]
gat_labels = [r'GAT Layer 1', r'GAT Layer 2', r'GAT Layer 3']

for gi, gx in enumerate(gat_x):
    fc = '#E8F4F8' if gi == 0 else ('#D6ECF2' if gi == 1 else '#C4E4ED')
    _box(ax, gx, 48, 13, 14, gat_labels[gi],
         fc=fc, ec=NPG['blue'], fontsize=5.6, fontweight='bold', rounding=0.02)
    # LayerNorm + Residual annotation below each GAT
    ax.text(gx + 6.5, 44.5, 'LayerNorm + Residual',
            ha='center', va='center', fontsize=4.2, color=NPG['navy'],
            style='italic')
    # attention weight α_ij output (small arrow up from each GAT)
    ax.plot([gx + 10, gx + 10], [62, 67], color=NPG['blue'], lw=0.6, zorder=3)
    ax.annotate('', xy=(gx + 10, 67), xytext=(gx + 10, 62),
                arrowprops=dict(arrowstyle='-|>', color=NPG['blue'], lw=0.6,
                                connectionstyle='arc3,rad=0'))
    ax.text(gx + 10, 69, r'$\alpha_{ij}^{(' + str(gi+1) + r')}$',
            ha='center', va='bottom', fontsize=5, color=NPG['blue'])

# Edge feature → GAT layer connections (dashed down to each GAT)
for gi, gx in enumerate(gat_x):
    ax.plot([gx + 6.5, gx + 6.5], [76, 62], color='#D4A017', lw=0.5,
            linestyle='dotted', alpha=0.7, zorder=2)
    if gi > 0:
        ax.annotate('', xy=(gx + 6.5, 62), xytext=(gx + 6.5, 76),
                    arrowprops=dict(arrowstyle='-|>', color='#D4A017', lw=0.5,
                                    linestyle='dotted',
                                    connectionstyle='arc3,rad=0'), zorder=2)

# Connecting arrows between GAT layers (horizontal blue forward flow)
for gi in range(2):
    x_from = gat_x[gi] + 13
    x_to = gat_x[gi + 1]
    _arrow(ax, x_from, 55, x_to, 55, color=NPG['blue'], lw=0.9)

# Input Embed → first GAT
_arrow(ax, 21, 55, 23, 55, color=NPG['blue'], lw=0.9)

# --- Node Embed h_i^(L) ---
_box(ax, 72, 48, 9, 14, r'Node Embed' + '\n' + r'$h_i^{(L)}$',
     fc='#E8EDF5', ec=NPG['navy'], fontsize=5.6, rounding=0.02)
_arrow(ax, 70, 55, 72, 55, color=NPG['blue'], lw=0.9)

# --- Output MLP with zero-init ---
_box(ax, 83, 48, 9, 14, 'Output\nMLP',
     fc='#E8F4F8', ec=NPG['blue'], fontsize=6, fontweight='bold', rounding=0.02)
_arrow(ax, 81, 55, 83, 55, color=NPG['navy'], lw=0.9)
# zero-init label
ax.text(87.5, 44.5, 'zero-init', ha='center', va='center', fontsize=4.8,
        color=NPG['red'], fontweight='bold', style='italic')

# --- Δh_i output — aligned horizontally with Output MLP ---
_box(ax, 94, 51, 5.5, 9, r'$\Delta h_i$',
     fc='white', ec=NPG['blue'], fontsize=6, fontweight='bold', rounding=0.02)
_arrow(ax, 92, 55, 94, 55, color=NPG['blue'], lw=0.8)  # Output MLP → Δh_i (horizontal)

# --- h_base,i (min-distance base barrier) ---
_box(ax, 72, 18, 12, 10, r'$h_{\mathrm{base},i}$' + '\n(min-dist)',
     fc='#F5F5F5', ec=NPG['gray'], fontsize=5.3, rounding=0.02)
ax.text(78, 14, r'$\min_{j}\|p_i{-}p_j\|{-}d_{\mathrm{safe}}$',
        ha='center', va='center', fontsize=4.6, color=NPG['gray'])

# --- Sum node ⊕ ---
circle = Circle((91.5, 30), 3.0, fc='white', ec=NPG['red'], lw=1.0, zorder=3)
ax.add_patch(circle)
ax.text(91.5, 30, r'$\oplus$', ha='center', va='center', fontsize=7,
        fontweight='bold', color=NPG['red'], zorder=4)

_arrow(ax, 96.5, 51, 96.5, 30, color=NPG['blue'], lw=0.8)     # Δh_i → down to y=30
# Arrow from Δh_i path to ⊕ (horizontal left into left side of circle)
ax.plot([96.5, 88.5], [30, 30], color=NPG['blue'], lw=0.8, zorder=2)
ax.annotate('', xy=(88.5, 30), xytext=(89.0, 30),
            arrowprops=dict(arrowstyle='-|>', color=NPG['blue'], lw=0.8,
                            connectionstyle='arc3,rad=0', mutation_scale=10), zorder=2)
# h_base → ⊕ (L-shaped: horizontal right, vertical up)
ax.plot([84, 91.5], [23, 23], color=NPG['gray'], lw=0.7, zorder=2)
ax.plot([91.5, 91.5], [23, 27], color=NPG['gray'], lw=0.7, zorder=2)
ax.annotate('', xy=(91.5, 27), xytext=(91.5, 23),
            arrowprops=dict(arrowstyle='-|>', color=NPG['gray'], lw=0.7,
                            connectionstyle='arc3,rad=0'), zorder=2)

# --- Adaptive barrier h_θ(s_i) → CBF-QP ---
_box(ax, 72, 2, 22, 8, r'Adaptive Barrier  $h_\theta(s_i) \to$ CBF-QP',
     fc='#FBEAE8', ec=NPG['red'], fontsize=5.6, fontweight='bold', rounding=0.02)
# ⊕ → Adaptive Barrier (L-shaped: vertical down, horizontal left)
ax.plot([91.5, 91.5], [27, 10], color=NPG['red'], lw=1.0, zorder=2)
ax.plot([91.5, 83], [10, 10], color=NPG['red'], lw=1.0, zorder=2)
ax.annotate('', xy=(83, 10), xytext=(91.5, 10),
            arrowprops=dict(arrowstyle='-|>', color=NPG['red'], lw=1.0,
                            connectionstyle='arc3,rad=0'), zorder=2)

# CBF-QP constraint label
ax.text(50, -1, r'$h_\theta(s_i) \geq 0$  (safety constraint)',
        ha='center', va='center', fontsize=5.5, color=NPG['red'], fontweight='bold')

plt.savefig(OUT / 'gnn_cbf.pdf')
plt.savefig(OUT / 'gnn_cbf.png')
plt.close()
print('2/2 gnn_cbf')
print('Done.')
